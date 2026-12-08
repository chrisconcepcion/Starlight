#include "ops/launcher/argmax.h"

#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/argmax.cuh"
#include "ops/wrapper/logit_dump.h"
#include "core/device.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace starlight::ops::detail {
namespace {

struct LogitDumpCfg {
    const char* path = nullptr;
    const char* arm  = "arm";
    int rows         = -1;
    bool enabled     = false;
    bool window      = false;
};

std::mutex& dump_mu_ref() {
    static std::mutex m;
    return m;
}

const LogitDumpCfg& logit_dump_cfg() {
    static const LogitDumpCfg cfg = [] {
        LogitDumpCfg c;
        if (const char* p = std::getenv("STARLIGHT_LOGIT_DUMP"); p && p[0]) {
            c.path    = p;
            c.enabled = true;
            if (const char* a = std::getenv("STARLIGHT_LOGIT_DUMP_ARM"); a && a[0]) { c.arm = a; }
            if (const char* r = std::getenv("STARLIGHT_LOGIT_DUMP_ROWS"); r && r[0]) {
                c.rows = std::atoi(r);
            }
            if (const char* w = std::getenv("STARLIGHT_LOGIT_DUMP_WINDOW"); w && w[0]) {
                c.window = std::strstr(w, "stage") != nullptr;
            }
        }
        return c;
    }();
    return cfg;
}

void logit_dump_maybe(const Tensor& logits, const Tensor& out, std::int32_t valid_rows,
                      cudaStream_t stream) {
    const LogitDumpCfg& cfg = logit_dump_cfg();
    if (!cfg.enabled) { return; }
    static const bool filter_warned = [] {
        if (logit_dump_cfg().rows <= 0) {
            std::fprintf(stderr, "[logit-dump] STARLIGHT_LOGIT_DUMP set but STARLIGHT_LOGIT_DUMP_ROWS "
                                 "unset/refuses-match: emitting NOTHING (served-token door is "
                                 "indistinguishable from proposal doors by shape alone; set "
                                 "ROWS=<valid_rows of the lm-head door>)\n");
            return true;
        }
        return false;
    }();
    (void)filter_warned;
    if (cfg.rows <= 0 || valid_rows != cfg.rows) { return; }
    static std::mutex& dump_mu = dump_mu_ref();
    static FILE* fp     = nullptr;
    static long long t_next = 0;
    static std::vector<__nv_bfloat16> raw_host;
    static std::vector<float> col_f32;
    static std::vector<std::int32_t> tok_host;
    const std::int32_t T = logits.ne[1];
    if (T != 1 && !cfg.window) { return; }
    {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap != cudaStreamCaptureStatusNone) {
            static bool skip_printed = false;
            if (!skip_printed) {
                skip_printed = true;
                std::fprintf(stderr, "[logit-dump] emission skipped under stream capture -- "
                                      "boot-warmup graphs expected; SERVE census rows must be "
                                      "eager steps (census = graphs=off era law, 209 release)\n");
                std::fflush(stderr);
            }
            return;
        }
    }
    const std::int32_t physical_rows = logits.ne[0];
    std::lock_guard<std::mutex> lock(dump_mu);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (raw_host.size() < static_cast<std::size_t>(valid_rows) * T) {
        raw_host.resize(static_cast<std::size_t>(valid_rows) * T);
        col_f32.resize(static_cast<std::size_t>(valid_rows) * T);
        tok_host.resize(static_cast<std::size_t>(T));
    }
    CUDA_CHECK(cudaMemcpy(raw_host.data(), logits.data,
                          static_cast<std::size_t>(valid_rows) * T * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tok_host.data(), out.data, static_cast<std::size_t>(T) * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost));
    if (fp == nullptr) {
        fp = std::fopen(cfg.path, "a");
        if (fp == nullptr) {
            std::fprintf(stderr, "[logit-dump] cannot open %s -- dump disabled\n", cfg.path);
            const_cast<LogitDumpCfg&>(cfg).enabled = false;
            return;
        }
    }
    if (cfg.window) {
        logit_dump_window().rows.clear();
        logit_dump_window().staged = false;
    }
    for (std::int32_t t = 0; t < T; ++t) {
        float* col = col_f32.data() + static_cast<std::size_t>(t) * valid_rows;
        const std::int64_t col_base = static_cast<std::int64_t>(t) * physical_rows;
        for (std::int32_t v = 0; v < valid_rows; ++v) {
            col[v] = __bfloat162float(raw_host[col_base + v]);
        }
        LogitDumpRow r = logit_dump_scan(col, valid_rows);
        if (r.chosen_id != tok_host[t]) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "[logit-dump] scan/sampler DISAGREE at col %d: scan=%d "
                                      "sampler=%d -- tie grammar drifted; dump suspect\n",
                             t, r.chosen_id, tok_host[t]);
            }
            r.chosen_id = tok_host[t];
        }
        if (cfg.window) { logit_dump_window().rows.push_back(r); continue; }
        std::string line = logit_dump_line(cfg.arm, t_next++, r);
        std::fwrite(line.data(), 1, line.size(), fp);
        std::fputc('\n', fp);
    }
    if (cfg.window && !logit_dump_window().rows.empty()) { logit_dump_window().staged = true; }
    if (!cfg.window) { std::fflush(fp); }
}

}

void argmax_logit_dump_maybe(const Tensor& logits, const Tensor& out, std::int32_t valid_rows,
                             cudaStream_t stream) {
    logit_dump_maybe(logits, out, valid_rows, stream);
}

int argmax_logit_dump_commit(int count) {
    const LogitDumpCfg& cfg = logit_dump_cfg();
    if (!cfg.enabled || !cfg.window || count <= 0) { return 0; }
    std::lock_guard<std::mutex> lock(dump_mu_ref());
    static FILE* cfp = nullptr;
    static long long ct_next = 0;
    if (cfp == nullptr) { cfp = std::fopen(cfg.path, "a"); }
    if (cfp == nullptr) { return 0; }
    if (!logit_dump_window().staged) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "[logit-dump] commit with NO staged window -- verify path did "
                                  "not pass the rows filter (wrong ROWS?) or commit precedes "
                                  "verify; under TP2 also means the merged staging never ran "
                                  "(census leg unarmed at the verify door); printing once, "
                                  "returning 0\n");
        }
        return 0;
    }
    return starlight::ops::logit_dump_commit_to(cfp, cfg.arm, ct_next, count);
}

int argmax_logit_dump_stage_merged(const LogitDumpMerged* rows, int cols) {
    const LogitDumpCfg& cfg = logit_dump_cfg();
    if (!cfg.enabled || !cfg.window || cols <= 0 || rows == nullptr) { return 0; }
    std::lock_guard<std::mutex> lock(dump_mu_ref());
    auto& w = logit_dump_window();
    w.rows.clear();
    for (int i = 0; i < cols; ++i) {
        w.rows.push_back(starlight::ops::LogitDumpRow{rows[i].chosen_tok, rows[i].chosen_val,
                                                   rows[i].rival_tok, rows[i].rival_val});
    }
    w.staged = !w.rows.empty();
    return static_cast<int>(w.rows.size());
}

namespace {

constexpr std::int32_t kFullPhysicalRows      = 248320;
constexpr std::int32_t kFullValidRows         = 248077;
constexpr std::int32_t kShortlistRows         = 131072;
constexpr std::int32_t kSmallAggregateColumns = 8;
constexpr int kFullAggregateBlock             = 128;
constexpr int kShortlistAggregateBlock        = 256;

int tiled_block_for(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t t_count) {
    if (t_count <= kSmallAggregateColumns) { return kArgmaxBlock; }
    if (physical_rows == kFullPhysicalRows && valid_rows == kFullValidRows) {
        return kFullAggregateBlock;
    }
    if (physical_rows == kShortlistRows && valid_rows == kShortlistRows) {
        return kShortlistAggregateBlock;
    }
    return kArgmaxBlock;
}

void argmax_tiled_atomic_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                int block, cudaStream_t stream);

}

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                   cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    if (t_count == 0) { return; }

    constexpr int kTileElems = kArgmaxBlock * kArgmaxItemsPerThread;
    const int tiled_blocks   = div_up(valid_rows, kTileElems);
    if (tiled_blocks < 2) {
        argmax_kernel<<<static_cast<unsigned int>(t_count), kArgmaxBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
            valid_rows, physical_rows);
        CUDA_CHECK(cudaGetLastError());
        logit_dump_maybe(logits, out, valid_rows, stream);
        return;
    }

    argmax_tiled_atomic_launch(logits, out, valid_rows,
                               tiled_block_for(physical_rows, valid_rows, t_count), stream);
    logit_dump_maybe(logits, out, valid_rows, stream);
}

namespace {

void argmax_tiled_atomic_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                int block, cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    const int tiled_blocks           = div_up(valid_rows, block * kArgmaxItemsPerThread);
    for_each_token_slice(t_count, 1, [&](int token_offset, int token_count) {
        const Tensor logits_slice = logits.slice(1, token_offset, token_count);
        Tensor out_slice          = out.slice(0, token_offset, token_count);
        CUDA_CHECK(cudaMemsetAsync(out_slice.data, 0,
                                   static_cast<std::size_t>(token_count) * sizeof(std::int32_t),
                                   stream));
        const dim3 grid(static_cast<unsigned int>(tiled_blocks),
                        static_cast<unsigned int>(token_count));
        argmax_tiled_atomic_kernel<<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits_slice.data),
            static_cast<std::int32_t*>(out_slice.data), valid_rows, physical_rows);
        CUDA_CHECK(cudaGetLastError());
    });
}

}
}
