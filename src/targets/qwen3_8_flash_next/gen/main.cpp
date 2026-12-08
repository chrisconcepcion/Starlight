#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <condition_variable>
#include <iterator>
#include <mutex>
#include <numeric>
#include <sched.h>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_profiler_api.h>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#include <memory>
#include <random>

#include "gen_cli.h"
#include "chat_template.h"
#include "cpu_pool_plan.h"
#include "generator.h"
#include "host_probe.h"
#include "ram_plan.h"
#include "loan_guard.h"
#include "serve_http.h"
#include "start_selftest.h"
#if defined(STARLIGHT_FN_SERVE)
#include "multichat_serve.h"
#endif
#include "spec_depth.h"
#include "spec_gate.h"
#include "suffix_drafter.h"
#include "tokenizer.h"
#include "vision_client.h"

using namespace starlight;
using namespace starlight::flash_next;


static constexpr float kDraftTauDefault = 0.8f;

static constexpr int kKvHostRowsDefault = 32768;



static void memtrace(const char* what) {
    static const bool on = std::getenv("STARLIGHT_FN_MEMTRACE") != nullptr;
    if (!on) return;
    std::size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { cudaGetLastError(); return; }
    std::fprintf(stderr, "[memtrace] %-38s used %8.1f MiB  free %8.1f MiB\n", what, double(t - f) / 1048576.0, double(f) / 1048576.0);
}

int main(int argc, char** argv) {
    const std::vector<std::string> start_words(argv, argv + argc);
    const int selftest_attempt = start_policy::selftest_attempt(std::getenv("STARLIGHT_FN_SELFTEST_ATTEMPT"));
    const int selftest_attempts = start_policy::selftest_max_attempts(std::getenv("STARLIGHT_FN_SELFTEST_TRIES"));
    if (selftest_attempt > 1) {
        std::fprintf(stderr, "flash_next: start %d of %d: the previous start's self-test failed; waiting 3 s for the driver to give the card's memory back\n", selftest_attempt, selftest_attempts);
        std::this_thread::sleep_for(std::chrono::seconds(3));
    }
    std::string gguf, experts_gguf, prompt, chat, system, ids_arg, effort;
    int n_new = 64, max_ctx = 4096;
    bool no_think = false, encode_only = false, score = false, score_fast = false;
    std::string check_ple;
    std::string check_k15b;
    int score_from = 1, score_chunk = 8;
    std::string seqs_text, kl_save_path, kl_ref_path, score_out_path;
    struct ScoreImg {
        int begin = 0, nx = 0, ny = 0;
        std::uint64_t seed = 0;
        double rms = 0.05;
    };
    std::vector<ScoreImg> score_imgs;
    int kl_k = 64;
    double cache_gib = -1;
    int reserve_mib = kDefaultReserveMiB;
    if (const char* rm = std::getenv("STARLIGHT_FN_RESERVE_MIB")) reserve_mib = std::atoi(rm);
    int prefill_chunk = 1024;
    int prefill_loan = 16384;
    int chunk_ring = 32;
    bool prefetch = true;
    int measure_after = 0;
    double host_arena_pool_mib = -1;
    double host_arena_gib = -1;
    std::string ram_gib_arg;
    int spec_k = 0;
    std::string mtp_path;
    int mtp_probe = 0;
    int mtp_depth = 4;
    std::string drafter_name = "suffix";
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
    std::string dflash_path;
#endif
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    std::string loop_adapter_path;
    int loop_passes = 1;
    float loop_cd_omega = 0.0f;
#endif
    int dev_id = 0;
    bool kv_host_tier = false;
    int kv_host_rows = 0;
    bool kv_host_rows_set = false;
    int pp_split = 0;
    int pp_device = 1;
    bool tp2 = false;
    int tp_world = 1;
    int serve_port = 0;
    int lanes = 1;
    int idle_lane_ttl_s = 0;
    std::string serve_host = "127.0.0.1", serve_model = "qwen3.8-flash-next";
    std::string serve_api_keys_file, serve_admin_key, serve_api_key;
    int serve_max_tokens = 4096;
    std::string vision_mmproj, vision_helper;
    int vision_threads = 6, vision_max_tokens = 1024;
    bool vision_chip = false;
    SamplerOptions so;
    GenCliExtras xo;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--gguf") gguf = next();
        else if (a == "--experts-gguf") experts_gguf = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--chat") chat = next();
        else if (a == "--system") system = next();
        else if (a == "--effort") effort = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--ids-file") {
            std::ifstream f(next());
            ids_arg.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            while (!ids_arg.empty() && (ids_arg.back() == '\n' || ids_arg.back() == '\r' || ids_arg.back() == ' ')) ids_arg.pop_back();
            if (ids_arg.find(';') != std::string::npos) {
                seqs_text = ids_arg;
                const std::size_t nl = ids_arg.find('\n');
                const std::string line1 = ids_arg.substr(0, nl);
                ids_arg = line1.substr(line1.find(';') + 1);
            }
        }
        else if (a == "--kl-save") kl_save_path = next();
        else if (a == "--kl-ref") kl_ref_path = next();
        else if (a == "--kl-k") kl_k = std::atoi(next());
        else if (a == "--score-out") score_out_path = next();
        else if (a == "--score-image-span") {
            const char* v = next();
            ScoreImg si;
            unsigned long long sd = 0;
            const int got = std::sscanf(v, "%d,%d,%d,%llu,%lf", &si.begin, &si.nx, &si.ny, &sd, &si.rms);
            if (got < 4 || si.begin < 0 || si.nx < 1 || si.ny < 1 || !(si.rms > 0)) {
                std::fprintf(stderr, "--score-image-span %s: want BEGIN,NX,NY,SEED[,RMS] (BEGIN >= 0, NX, NY >= 1, RMS > 0)\n", v);
                return 2;
            }
            si.seed = sd;
            score_imgs.push_back(si);
        }
        else if (a == "--n") n_new = std::atoi(next());
        else if (a == "--max-ctx") max_ctx = std::atoi(next());
        else if (a == "--no-think") no_think = true;
        else if (a == "--expert-cache-gib") cache_gib = std::atof(next());
        else if (a == "--reserve-mib") reserve_mib = std::atoi(next());
        else if (a == "--prefill-chunk") prefill_chunk = std::atoi(next());
        else if (a == "--prefill-loan") prefill_loan = std::atoi(next());
        else if (a == "--chunk-ring") chunk_ring = std::atoi(next());
        else if (a == "--host-arena-gib") host_arena_gib = std::atof(next());
        else if (a == "--ram-gib") ram_gib_arg = next();
        else if (a == "--kv-host-tier") kv_host_tier = true;
        else if (a == "--kv-host-tier-rows") { kv_host_tier = true; kv_host_rows_set = true; kv_host_rows = std::atoi(next()); }
        else if (a == "--host-arena-pool-mib") host_arena_pool_mib = std::atof(next());
        else if (a == "--measure-after") measure_after = std::atoi(next());
        else if (a == "--prefetch") prefetch = true;
        else if (a == "--no-prefetch") prefetch = false;
        else if (a == "--score") score = true;
        else if (a == "--score-from") score_from = std::atoi(next());
        else if (a == "--score-chunk") score_chunk = std::atoi(next());
        else if (a == "--score-fast") { score = true; score_fast = true; }
        else if (a == "--encode-only") encode_only = true;
        else if (a == "--check-ple-sidecar") check_ple = next();
        else if (a == "--check-k15b") check_k15b = next();
        else if (a == "--temp") so.temperature = static_cast<float>(std::atof(next()));
        else if (a == "--top-k") so.top_k = std::atoi(next());
        else if (a == "--top-p") so.top_p = static_cast<float>(std::atof(next()));
        else if (a == "--seed") so.seed = std::strtoull(next(), nullptr, 10);
        else if (a == "--spec") spec_k = std::atoi(next());
        else if (a == "--car") {
            const std::string v = next();
            setenv("STARLIGHT_FN_CAR", (v == "off" || v == "none" || v == "no") ? "0" : v.c_str(), 1);
        }
        else if (a == "--car-keep") setenv("STARLIGHT_FN_CAR_KEEP", next(), 1);
        else if (a == "--mtp") mtp_path = next();
        else if (a == "--mtp-probe") mtp_probe = std::atoi(next());
        else if (a == "--mtp-depth") mtp_depth = std::atoi(next());
        else if (a == "--spec-keep-p") setenv("STARLIGHT_FN_SPEC_KEEP_P", next(), 1);
        else if (a == "--drafter") drafter_name = next();
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
        else if (a == "--dflash") dflash_path = next();
#endif
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        else if (a == "--loop-adapter") loop_adapter_path = next();
        else if (a == "--loop-passes") loop_passes = std::atoi(next());
        else if (a == "--loop-cd-omega") loop_cd_omega = static_cast<float>(std::atof(next()));
#endif
        else if (a == "--device") dev_id = std::atoi(next());
        else if (a == "--pp-split") pp_split = std::atoi(next());
        else if (a == "--pp-device") pp_device = std::atoi(next());
        else if (a == "--tp2") tp2 = true;
        else if (a == "--serve") serve_port = std::atoi(next());
        else if (a == "--lanes" || a == "--max-concurrency") lanes = std::max(1, std::atoi(next()));
        else if (a == "--idle-lane-ttl-s") idle_lane_ttl_s = std::max(0, std::atoi(next()));
        else if (a == "--api-keys-file") serve_api_keys_file = next();
        else if (a == "--admin-key") serve_admin_key = next();
        else if (a == "--api-key") serve_api_key = next();
        else if (a == "--host") serve_host = next();
        else if (a == "--model-id") serve_model = next();
        else if (a == "--serve-max-tokens") serve_max_tokens = std::atoi(next());
        else if (a == "--vision-mmproj") vision_mmproj = next();
        else if (a == "--vision-helper") vision_helper = next();
        else if (a == "--vision-threads") vision_threads = std::atoi(next());
        else if (a == "--vision-max-tokens") vision_max_tokens = std::atoi(next());
        else if (a == "--vision-chip") vision_chip = true;
        else if (xo.parse(a, next)) {}
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (!score_imgs.empty() && !score_fast) {
        std::fprintf(stderr, "flash_next_gen: --score-image-span belongs to --score-fast (the cell's test pictures)\n");
        return 2;
    }
    {
        const std::string why = xo.validate(so, n_new, int(!prompt.empty()) + int(!chat.empty()) + int(!ids_arg.empty()));
        if (!why.empty()) {
            std::fprintf(stderr, "flash_next_gen: %s\n", why.c_str());
            return 2;
        }
        so = xo.apply(so);
        if (!xo.prompt_file.empty()) {
            std::string err;
            if (!read_whole_file(xo.prompt_file, prompt, &err) || prompt.empty()) {
                std::fprintf(stderr, "flash_next_gen: %s\n", err.empty() ? "the prompt file is empty" : err.c_str());
                return 2;
            }
        }
    }
    constexpr double kSpecKeepBuildDefault = kSpecKeepDefault;
    double spec_keep_p = kSpecKeepBuildDefault;
    {
        std::string why;
        const char* keep_text = std::getenv("STARLIGHT_FN_SPEC_KEEP_P");
        if (!parse_keep_p(keep_text, &spec_keep_p, &why, kSpecKeepBuildDefault)) {
            std::fprintf(stderr, "flash_next_gen: %s\n", why.c_str());
            return 2;
        }
        const bool named = keep_text && keep_text[0];
        if (spec_keep_p > 0.0)
            std::fprintf(stderr, "flash_next_gen: relaxed acceptance ON (--spec-keep-p %g): named on (--spec-keep-p 0 turns it off); a guess of the guess head that is not the full model's own draw is kept when the full model gives it at least %g of the probability, "
                                 "and the guess is written; it applies to requests that sample (temperature above 0, no presence penalty) and to windows the guess head drafted (a copy window keeps the exact rule); the same seed no longer gives the same text\n",
                         spec_keep_p, spec_keep_p);
        else if (named
        )
            std::fprintf(stderr, "flash_next_gen: relaxed acceptance OFF (--spec-keep-p %s):%s the exact rule, a guess of the guess head is kept only when it is the full model's own draw\n",
                         named ? keep_text : "0", named ? "" : " the default of this build (--spec-keep-p P turns it on);");
    }
    if (const char* e = std::getenv("STARLIGHT_FN_PREFILL_CHUNK")) prefill_chunk = std::atoi(e);
    if (const char* e = std::getenv("STARLIGHT_FN_PREFILL_LOAN")) prefill_loan = std::atoi(e);
    {
        std::size_t guard_bytes = 0;
        std::string guard_why;
        if (!loanguard::resolve_kib(std::getenv("STARLIGHT_FN_LOAN_GUARD"), std::getenv("STARLIGHT_FN_LOAN_GUARD_UNSAFE_OFF"), &guard_bytes, &guard_why)) {
            std::fprintf(stderr, "flash_next: %s\n", guard_why.c_str());
            return 2;
        }
    }
    {
        static constexpr const char* kCarServeDefault = "0.4";
        const char* e = std::getenv("STARLIGHT_FN_CAR");
        if (serve_port > 0) {
            const bool def_on = std::atof(kCarServeDefault) > 0.0;
            if (!e && def_on) {
                setenv("STARLIGHT_FN_CAR", kCarServeDefault, 1);
                std::fprintf(stderr, "flash_next: cache-aware routing (CAR) is ON by default for --serve: delta %s, keep 3, prefetch width 6 (decode +25..30 %% on greedy 8k, own-text KL vs the plain router 0.0063 +- 0.0007 measured at delta 0.4; --car 0.3 trades ~5 %% speed for ~0.001 less). "
                                     "Relaunch with --car off (or STARLIGHT_FN_CAR=0) for the plain router; --car DELTA / --car-keep N tune it\n", kCarServeDefault);
            } else if (!e || std::atof(e) <= 0.0) {
                std::fprintf(stderr, "flash_next: cache-aware routing OFF (%s): the plain top-K router\n", e ? "STARLIGHT_FN_CAR=0 / --car off" : "the build default");
            } else {
                const char* k = std::getenv("STARLIGHT_FN_CAR_KEEP");
                std::fprintf(stderr, "flash_next: cache-aware routing (CAR) ON (delta %s, keep %s): --car off (or STARLIGHT_FN_CAR=0) is the plain top-K router\n", e, k ? k : "3");
            }
        }
    }
    if (!ram_gib_arg.empty()) {
        double mem_total_gib = 0;
        if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof line, f)) {
                unsigned long long kb = 0;
                if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) mem_total_gib = double(kb) / 1048576.0;
            }
            std::fclose(f);
        }
        const starlight::flash_next::RamPlan rp = starlight::flash_next::plan_ram(ram_gib_arg, mem_total_gib);
        if (!rp.valid) {
            std::fprintf(stderr, "flash_next_gen: %s\n", rp.note.c_str());
            return 2;
        }
        std::fprintf(stderr, "flash_next: %s\n", rp.note.c_str());
        if (rp.tier_gib > 0) {
            if (const char* pe = std::getenv("STARLIGHT_FN_PIN_GIB"); pe && pe[0])
                std::fprintf(stderr, "flash_next: STARLIGHT_FN_PIN_GIB=%s is set in the environment and decides the tier; --ram-gib does not override it\n", pe);
            else {
                char tv[32];
                std::snprintf(tv, sizeof tv, "%.1f", rp.tier_gib);
                setenv("STARLIGHT_FN_PIN_GIB", tv, 1);
            }
        }
        if (host_arena_gib < 0) host_arena_gib = rp.arena_gib;
        {
            char tv[32];
            std::snprintf(tv, sizeof tv, "%.1f", rp.n_gib);
            setenv("STARLIGHT_FN_RAM_ASSIGNED_GIB", tv, 1);
        }
    } else if (const char* pe = std::getenv("STARLIGHT_FN_PIN_GIB"); pe && pe[0]) {
        if (std::strcmp(pe, "all") == 0) {
            std::fprintf(stderr, "flash_next_gen: STARLIGHT_FN_PIN_GIB=all names no RAM assignment: no lock ceiling is set and the engine locks whatever the kernel grants (the arm the pre-2026-11-18 receipts ran under)\n");
        } else {
            char* endp = nullptr;
            const double tier = std::strtod(pe, &endp);
            if (endp != pe && *endp == '\0' && tier > 0.0) {
                char tv[32];
                std::snprintf(tv, sizeof tv, "%.1f", tier + starlight::flash_next::kRamWorkingSetGiB);
                setenv("STARLIGHT_FN_RAM_ASSIGNED_GIB", tv, 1);
                std::fprintf(stderr, "flash_next_gen: STARLIGHT_FN_PIN_GIB=%s: %.1f GiB of expert tier + %.1f GiB working set = %.1f GiB assigned; the engine locks nothing above its assignment (task 1849's RAM law)\n",
                             pe, tier, starlight::flash_next::kRamWorkingSetGiB, tier + starlight::flash_next::kRamWorkingSetGiB);
            }
        }
    }
    const char* const cpu_miss_env = std::getenv("STARLIGHT_FN_CPU_MISS");
    const bool cpu_miss_on = cpu_miss_env && cpu_miss_env[0] && cpu_miss_env[0] != '0';
    if (const char* cc = std::getenv("STARLIGHT_FN_CPU_CPUS"); (cc && std::strcmp(cc, "auto") == 0) || (!cc && cpu_miss_on)) {
        cpu_set_t aff;
        CPU_ZERO(&aff);
        std::vector<int> allowed;
        if (sched_getaffinity(0, sizeof aff, &aff) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &aff)) allowed.push_back(c);
        const CpuPoolPlan cp = plan_cpu_pool("/sys", allowed);
        if (cp.cpus.empty()) {
            unsetenv("STARLIGHT_FN_CPU_CPUS");
            std::fprintf(stderr, "flash_next: STARLIGHT_FN_CPU_CPUS=auto found no CPU to pin the pool to: the pool threads run unpinned\n");
        } else {
            setenv("STARLIGHT_FN_CPU_CPUS", format_cpu_list(cp.cpus).c_str(), 1);
            if (!std::getenv("STARLIGHT_FN_CPU_THREADS")) setenv("STARLIGHT_FN_CPU_THREADS", std::to_string(cp.cpus.size()).c_str(), 1);
            std::fprintf(stderr, "flash_next: %s\n", cp.note.c_str());
            if (cp.cpus.size() < 6)
                std::fprintf(stderr, "flash_next: the CPU-expert pool has only %zu cores here; it was measured with 12 (six P-cores and six E-cores of an i9-12900K: +4 %% at 3 GiB of cache, +33 %% at 1 GiB), and with six E-cores alone it LOST 14.5 %% at 3 GiB: on so small a pool the path may be slower than the copy path (STARLIGHT_FN_CPU_MISS=0 switches it off)\n", cp.cpus.size());
        }
    }
#if !defined(STARLIGHT_FN_SERVE)
    if (serve_port > 0) {
        std::fprintf(stderr, "--serve needs the HIP build with STARLIGHT_FN_SERVE (tools/port/flash_hip/CMakeLists.txt)\n");
        return 2;
    }
#endif
    if (gguf.empty() || (prompt.empty() && chat.empty() && ids_arg.empty() && serve_port <= 0 && check_ple.empty() && check_k15b.empty())) {
        std::fprintf(stderr, "usage: flash_next_gen --gguf SHARD1 (--prompt TEXT | --prompt-file FILE | --chat TEXT | --ids 1,2,3) [--n N] [--min-new N] [--max-ctx N] [--no-think] [--system TEXT] [--greedy | --temp T --top-k K --top-p P --presence-penalty X --seed S] [--print-token-ids] [--cold-only] [--kv-host-tier [--kv-host-tier-rows N]] [--host-arena-gib X|0 (auto default)] [--host-arena-pool-mib X|0 (default pool)] [--no-prefetch] [--prefill-chunk N] [--prefill-loan N] [--car off|DELTA] [--car-keep N] [--device D] [--pp-split N [--pp-device D]]\n");
        return 2;
    }
    if (lanes > 1 && (pp_split > 0 || drafter_name == "dflash")) {
        std::fprintf(stderr, "flash_next_gen: --lanes %d serves one card, the two-card tensor split (--tp2) or the four-chip split (--tp 4), with the model's own guess head or the suffix guess; it is not combined with %s (that engine keeps one chat's state)\n",
                     lanes, pp_split > 0 ? "--pp-split" : "--drafter dflash");
        return 2;
    }
    try {
        auto model = std::make_shared<artifact::GgufModel>(artifact::GgufModel::open_split(gguf));
        if (!check_ple.empty()) {
            const artifact::GgufModel side = artifact::GgufModel::open({std::filesystem::path(check_ple)});
            const std::string why = ple_sidecar_mismatch(*model, side, 64);
            std::printf("%s\n", why.empty() ? "PLE sidecar: equal to the model's table" : ("PLE sidecar: DIFFERENT: " + why).c_str());
            return why.empty() ? 0 : 1;
        }
        if (!check_k15b.empty()) {
            std::vector<K15bLayer> layers;
            int chunk = 0;
            const char* kf = std::getenv("STARLIGHT_FN_K15_FILE");
            const std::string why = k15b_mismatch(*model, 0, kf && kf[0] ? std::string(kf) : gguf + ".k15", check_k15b, 8, &layers, &chunk, true);
            if (why.empty()) std::printf("K15B: cut from the main sidecar: %zu layers, chunks of %d experts, %d chunks held in layer %d, every sampled page equal\n", layers.size(), chunk, __builtin_popcountll(layers.front().mask), layers.front().layer);
            else std::printf("K15B: DIFFERENT: %s\n", why.c_str());
            return why.empty() ? 0 : 1;
        }
        std::string overlay_spec;
        if (const char* ov = std::getenv("STARLIGHT_FN_OVERLAY")) {
            overlay_spec = ov;
            if (overlay_spec == "0" || overlay_spec == "none" || overlay_spec == "off") overlay_spec.clear();
        } else {
            std::filesystem::path g(gguf);
            std::string stem = g.stem().string();
            if (const std::size_t of = stem.rfind("-of-"); of != std::string::npos && of >= 6) stem.resize(of - 6);
            const std::filesystem::path def = g.parent_path() / (stem + ".hc-mxfp8.overlay.gguf");
            std::error_code ec;
            if (std::filesystem::is_regular_file(def, ec)) overlay_spec = def.string();
        }
        if (!overlay_spec.empty()) {
            const char* ov = overlay_spec.c_str();
            std::vector<flash_next::WeightOverlay> overlays;
            const std::string spec = ov;
            for (std::size_t p = 0; p <= spec.size();) {
                std::size_t q = spec.find(':', p);
                if (q == std::string::npos) q = spec.size();
                if (q > p) {
                    std::string item = spec.substr(p, q - p), only;
                    if (const std::size_t at = item.find('@'); at != std::string::npos) {
                        only = item.substr(at + 1);
                        item.resize(at);
                    }
                    overlays.push_back({std::make_shared<artifact::GgufModel>(artifact::GgufModel::open_split(std::filesystem::path(item))), only});
                }
                p = q + 1;
            }
            flash_next::set_weight_overlays(std::move(overlays));
            std::fprintf(stderr, "flash_next: weight overlay %s: %zu tensors replace the GGUF's\n", ov, flash_next::weight_overlay_tensor_count());
        }
        if (!experts_gguf.empty()) {
            flash_next::attach_experts_sidecar(experts_gguf);
            std::fprintf(stderr, "flash_next: Gyro experts sidecar %s (ffn_*_exps tensors override the main GGUF)\n", experts_gguf.c_str());
        } else {
            flash_next::register_base_trellis_rotation(*model);
        }
        FlashTokenizer tok(*model);
        std::vector<int> ids;
        if (!ids_arg.empty()) {
            for (std::size_t p = 0; p < ids_arg.size();) {
                std::size_t q = ids_arg.find(',', p);
                if (q == std::string::npos) q = ids_arg.size();
                ids.push_back(std::atoi(ids_arg.substr(p, q - p).c_str()));
                p = q + 1;
            }
        } else if (!chat.empty()) {
            std::vector<chat::Msg> msgs;
            if (!system.empty()) msgs.push_back({"system", system, ""});
            msgs.push_back({"user", chat, ""});
            ids = tok.encode(chat::render(msgs, !no_think, effort));
        } else {
            ids = tok.encode(prompt);
        }
        if (encode_only) {
            for (std::size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
            std::printf("\n");
            return 0;
        }
        EngineOptions eo;
        eo.max_ctx = max_ctx;
        eo.device = dev_id;
        if (kv_host_tier) {
            if (kv_host_rows_set && kv_host_rows <= 0) {
                std::fprintf(stderr, "flash_next_gen: --kv-host-tier-rows must be a positive number of rows (got %d)\n", kv_host_rows);
                return 2;
            }
            if (tp2 || pp_split > 0) {
                std::fprintf(stderr, "flash_next_gen: --kv-host-tier is for one card; it is not combined with --tp2 or --pp-split\n");
                return 2;
            }
            eo.kv_host_from = kv_host_rows_set ? kv_host_rows : kKvHostRowsDefault;
        }
        if (pp_split > 0) eo.layer_end = pp_split;
        if (tp2 && pp_split > 0) {
            std::fprintf(stderr, "flash_next_gen: --tp2 and --pp-split are two different splits of the two cards: pick one\n");
            return 2;
        }
        if (tp2) {
            eo.tp_rank = 0;
            eo.tp_world = 2;
        }
        eo.gguf_path = gguf;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (loop_passes < 1 || loop_passes > 3) {
            std::fprintf(stderr, "flash_next_gen: --loop-passes must be 1, 2, or 3 (got %d)\n", loop_passes);
            return 2;
        }
        if (loop_passes > 1 && loop_adapter_path.empty()) {
            std::fprintf(stderr, "flash_next_gen: --loop-passes %d requires --loop-adapter FILE\n", loop_passes);
            return 2;
        }
        if (!loop_adapter_path.empty() && pp_split > 0) {
            std::fprintf(stderr, "flash_next_gen: --loop-adapter cannot be combined with --pp-split\n");
            return 2;
        }
        if (!loop_adapter_path.empty()) {
            std::error_code ec;
            if (!std::filesystem::exists(loop_adapter_path, ec)) {
                std::fprintf(stderr, "flash_next_gen: --loop-adapter %s: no such file\n", loop_adapter_path.c_str());
                return 2;
            }
        }
        eo.loop_adapter_path = loop_adapter_path;
        eo.loop_passes = loop_passes;
        eo.loop_cd_omega = loop_cd_omega;
#endif
        eo.vision = (serve_port > 0 && !vision_mmproj.empty()) || !score_imgs.empty();
        {
            const char* k15 = std::getenv("STARLIGHT_FN_K15");
            std::error_code ec;
            if (!(k15 && k15[0] == '0') && std::filesystem::exists(gguf + ".k15", ec)) eo.k15_file = gguf + ".k15";
        }
        {
            const char* pe = std::getenv("STARLIGHT_FN_PLE_SIDECAR");
            const std::string v = pe ? pe : "";
            const bool automatic = v.empty() || v == "auto";
            std::error_code ec;
            if (v != "0" && !std::getenv("STARLIGHT_FN_PLE_FILE")) {
                const std::string p = automatic ? gguf + ".ple" : v;
                if (std::filesystem::exists(p, ec)) {
                    eo.ple_file = p;
                } else if (!automatic) {
                    std::fprintf(stderr, "flash_next_gen: STARLIGHT_FN_PLE_SIDECAR=%s: no such file\n", p.c_str());
                    return 2;
                }
            }
        }
        {
            const char* kb = std::getenv("STARLIGHT_FN_K15B");
            const std::string v = kb ? kb : "";
            const bool automatic = v.empty() || v == "auto";
            std::error_code ec;
            if (v != "0" && !eo.k15_file.empty()) {
                const std::string p = automatic ? gguf + ".k15b" : v;
                if (std::filesystem::exists(p, ec)) {
                    eo.k15b_file = p;
                } else if (!automatic) {
                    std::fprintf(stderr, "flash_next_gen: STARLIGHT_FN_K15B=%s: no such file\n", p.c_str());
                    return 2;
                }
            }
        }
        memtrace("before the engine");
        eo.lanes = lanes;
        Engine eng(model, eo);
        memtrace("engine constructed (scratch, rope, ...)");
        std::unique_ptr<Engine> tail;
        if (tp2) {
            EngineOptions eo2 = eo;
            eo2.device = pp_device;
            eo2.tp_rank = 1;
            eo2.tp_world = 2;
            eo2.head = false;
            tail = std::make_unique<Engine>(model, eo2);
            memtrace("tensor-split rank 1 constructed");
            eng.attach_tp_peer(tail.get());
        } else
        if (pp_split > 0) {
            EngineOptions eo2 = eo;
            eo2.device = pp_device;
            eo2.layer_begin = pp_split;
            if (const char* e = std::getenv("STARLIGHT_FN_PP_TAIL_BEGIN_DELTA")) eo2.layer_begin += std::atoi(e);
            eo2.layer_end = -1;
            eo2.head = false;
            tail = std::make_unique<Engine>(model, eo2);
            memtrace("tail stage constructed");
            eng.attach_peer(tail.get());
        }
        Generator gen(eng);
        if (mtp_path.empty() && (drafter_name == "mtp" || mtp_probe > 0) && model->find("blk." + std::to_string(eng.config().L) + ".nextn.eh_proj.weight")) {
            mtp_path = gguf;
            std::fprintf(stderr, "flash_next: the MTP head is in %s itself (blk.%d.nextn.*)\n", gguf.c_str(), eng.config().L);
        }
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
        if (drafter_name == "dflash") {
            if (dflash_path.empty()) {
                std::fprintf(stderr, "--drafter dflash needs --dflash FILE (the sidecar: tools/nvidia_flash/dflash2/convert_sidecar.py)\n");
                return 2;
            }
            if (!mtp_path.empty() || mtp_probe > 0) {
                std::fprintf(stderr, "--drafter dflash replaces the MTP head: drop --mtp / --mtp-probe\n");
                return 2;
            }
            eng.dflash_load(dflash_path);
            memtrace("dflash drafter loaded");
        }
#endif
        if (!mtp_path.empty()) { eng.mtp_load(mtp_path); memtrace("mtp head loaded"); }
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
        const bool use_df = drafter_name == "dflash";
#else
        constexpr bool use_df = false;
#endif
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        const bool use_loop1 = drafter_name == "loop1";
        const bool use_mtp_head = drafter_name == "mtp";
        const bool use_mtp = use_mtp_head || use_df || use_loop1;
        if (!use_mtp && drafter_name != "suffix") {
            std::fprintf(stderr, "--drafter takes loop1, mtp, dflash, or suffix\n");
            return 2;
        }
#else
        const bool use_mtp_head = drafter_name == "mtp";
        const bool use_mtp = use_mtp_head || use_df;
        if (!use_mtp && drafter_name != "suffix") {
            std::fprintf(stderr, "--drafter takes mtp or suffix\n");
            return 2;
        }
#endif
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (use_loop1) {
            if (loop_adapter_path.empty()) {
                std::fprintf(stderr, "--drafter loop1 needs --loop-adapter FILE\n");
                return 2;
            }
            if (spec_k <= 0) spec_k = 3;
            spec_k = std::min(spec_k, 7);
        } else
#endif
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
        if (use_df) {
            if (spec_k <= 0) spec_k = 7;
            spec_k = std::min(spec_k, 7);
        } else
#endif
        if (use_mtp_head) {
            if (!eng.mtp_loaded()) {
                std::fprintf(stderr, "--drafter mtp needs --mtp FILE\n");
                return 2;
            }
            if (mtp_probe > 0) {
                std::fprintf(stderr, "--drafter mtp and --mtp-probe both drive the head: pick one\n");
                return 2;
            }
            if (spec_k <= 0) spec_k = 4;
            spec_k = std::min(spec_k, 7);
            gen.set_mtp(true);
        }
        if (cache_gib != 0 || prefill_chunk > 0 || spec_k > 0 || lanes > 1) {
            const auto t0 = std::chrono::steady_clock::now();
            eng.preload_dense();
            memtrace("preload_dense (dense weights, KV, indexer)");
            const char* lend_env = std::getenv("STARLIGHT_FN_LEND_ALL");
            const bool lend_all = cache_gib != 0 && prefill_loan > 0 && (lend_env ? (lend_env[0] != '0') : !(lanes > 1 && tp2));
            const std::size_t chunk_bytes = prefill_chunk > 0 ? eng.enable_chunk_prefill(prefill_chunk, chunk_ring, prefill_loan, lend_all) : 0;
            memtrace("chunked prefill");
            if (spec_k > 0) eng.enable_spec_rollback();
            memtrace("spec rollback");
            if (lanes > 1) {
                eng.init_lanes(lanes);
                gen.init_lanes(lanes);
            }
            std::size_t taken = 0;
            if (cache_gib != 0) {
                reserve_mib = start_policy::clamp_reserve_mib(reserve_mib, start_policy::kDesktopGpu);
                const std::size_t cache_reserve_bytes = start_policy::cache_leave_bytes(reserve_mib, start_policy::kDesktopGpu);
#if defined(STARLIGHT_FN_GFX1100)
                std::fprintf(stderr, "flash_next: expert cache leaves %zu MiB of VRAM open (reserve %d MiB + %d MiB margin, desktop GPU)\n", cache_reserve_bytes >> 20, reserve_mib, start_policy::kDesktopMarginMiB);
#endif
                taken = eng.enable_expert_cache(cache_gib > 0 ? static_cast<std::size_t>(cache_gib * 1073741824.0) : 0, cache_reserve_bytes);
                if (host_arena_gib != 0 && taken > 0) eng.enable_host_arena(host_arena_gib > 0 ? static_cast<std::size_t>(host_arena_gib * 1073741824.0) : 0, host_arena_pool_mib);
                if (!prefetch) eng.set_prefetch(false);
            }
#if defined(__HIP_PLATFORM_AMD__)
            memtrace("expert cache + host arena");
            eng.prime_hw_queues();
            memtrace("HW queues primed");
            eng.prewarm_scratch();
            memtrace("scratch pre-grown");
#endif
            std::fprintf(stderr, "preload + chunk prefill (%.2f GiB) + expert cache (%.2f GiB): %.1f s\n", double(chunk_bytes) / 1073741824.0, double(taken) / 1073741824.0,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        const char* adapt_env = std::getenv("STARLIGHT_FN_SPEC_ADAPT");
        SpecDepth depth_policy(std::max(1, std::min(spec_k, k::kMaxT - 1)), use_mtp && !(adapt_env && adapt_env[0] == '0'));
        const char* gate_env = std::getenv("STARLIGHT_FN_SPEC_GATE");
        const bool gate_default_on = use_mtp && !(gate_env && gate_env[0] == '0'), gate_default_force = gate_env && gate_env[0] == 'f';
        SpecGate spec_gate(std::max(1, std::min(spec_k, k::kMaxT - 1)), gate_default_on);
        spec_gate.set_force(gate_default_force);
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
        if (use_df) spec_gate.set_enabled(false);
#endif
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (use_loop1) spec_gate.set_enabled(false);
#endif
        int depth_fixed = -1;
        int copy_default_min = 0, copy_default_k = 6;
        if (const char* ce = std::getenv("STARLIGHT_FN_COPY"); ce && *ce) {
            copy_default_min = std::atoi(ce);
            if (const char* comma = std::strchr(ce, ',')) copy_default_k = std::max(1, std::min(k::kMaxT - 1, std::atoi(comma + 1)));
        }
        int copy_lmin = copy_default_min, copy_kmax = copy_default_k;
        float draft_tau_default = kDraftTauDefault;
        if (const char* te = std::getenv("STARLIGHT_FN_DRAFT_TAU"); te && *te) draft_tau_default = std::max(0.2f, std::min(2.0f, static_cast<float>(std::atof(te))));
        float draft_tau = draft_tau_default;
        serve::JobQueue jobq;
        std::atomic<bool> engine_busy{false};
        if (serve_port > 0) eng.warm_snapshot_pool();
#if defined(__HIP_PLATFORM_AMD__)
        if (serve_port > 0) memtrace("snapshot pool warmed");
#endif
#if defined(STARLIGHT_FN_SERVE)
        std::unique_ptr<serve::VisionClient> vclient;
        std::unique_ptr<serve::HttpServer> http;
        struct SelftestThread {
            std::thread t;
            ~SelftestThread() { if (t.joinable()) t.detach(); }
        } selftest_thread;
        if (serve_port > 0) {
            serve::HttpConfig hc;
            hc.host = serve_host;
            hc.port = serve_port;
            hc.model_id = serve_model;
            hc.max_ctx = max_ctx;
            hc.default_max_tokens = serve_max_tokens;
            hc.api_keys_file = serve_api_keys_file;
            hc.admin_key = serve_admin_key;
            hc.api_key = serve_api_key;
            if (!vision_mmproj.empty()) {
                serve::VisionClient::Options vo;
                vo.helper = vision_helper;
                if (vo.helper.empty()) {
                    std::error_code ec;
                    vo.helper = (std::filesystem::read_symlink("/proc/self/exe", ec).parent_path() / "flash_vision_cpu").string();
                }
                vo.mmproj = vision_mmproj;
                vo.threads = std::max(1, vision_threads);
                vo.max_tokens = std::max(16, vision_max_tokens);
                const char* chip_env = std::getenv("STARLIGHT_FN_VISION_CHIP");
                const bool want_chip = vision_chip || (chip_env && chip_env[0] == '1');
                vclient = std::make_unique<serve::VisionClient>(vo);
                std::string verr;
                bool vision_ok = vclient->start(verr);
                if (vision_ok && vclient->n_embd() != eng.config().D) {
                    verr = "the encoder's rows are " + std::to_string(vclient->n_embd()) + " floats wide and this model's hidden size is " + std::to_string(eng.config().D) + " (the mmproj file belongs to another model)";
                    vision_ok = false;
                }
                if (vision_ok) {
                    serve::VisionClient* vc = vclient.get();
                    hc.encode_image = [vc](const std::string& bytes, std::shared_ptr<const serve::ImageEmb>& out, std::string& err) { return vc->encode(bytes, out, err); };
                    if (want_chip) std::fprintf(stderr, "serve: --vision-chip: this build has no picture reader on the chips: the CPU reader reads the pictures\n");
                } else {
                    std::fprintf(stderr, "serve: pictures are OFF (text only): %s\n", verr.c_str());
                    vclient.reset();
                }
            }
            auto open_port = [&http, hc, &jobq, &serve_host, serve_port, &serve_model, max_ctx, &drafter_name, spec_k]() -> bool {
            http = std::make_unique<serve::HttpServer>(hc, jobq);
            if (!http->start()) {
                std::fprintf(stderr, "serve: cannot listen on %s:%d\n", serve_host.c_str(), serve_port);
                    return false;
            }
            std::fprintf(stderr, "serve: ready -- http://%s:%d/v1 (model '%s', context %d, drafter %s, spec %d)\n", serve_host.c_str(), serve_port, serve_model.c_str(), max_ctx, drafter_name.c_str(), spec_k);
                return true;
            };
            if (start_policy::selftest_enabled(std::getenv("STARLIGHT_FN_SELFTEST"), start_policy::kDesktopGpu) && tp_world <= 1) {
                selftest_thread.t = std::thread([&, open_port]() {
                    std::fprintf(stderr, "serve: start self-test: start %d of %d: one answer of up to %d tokens through the engine loop before the port opens (STARLIGHT_FN_SELFTEST=0 switches it off)\n",
                                 selftest_attempt, selftest_attempts, selftest::kMaxTokens);
                    const selftest::Result r = selftest::ask(jobq);
                    const selftest::Action act = selftest::decide(r, selftest_attempt, selftest_attempts);
                    if (act == selftest::Action::Serve) {
                        std::fprintf(stderr, "serve: start self-test passed: %d prompt tokens, %d answer tokens, %.0f ms (start %d of %d)\n", r.prompt_tokens, r.completion_tokens, r.ms, selftest_attempt, selftest_attempts);
                        if (lanes <= 1) {
                            const bool flushed = selftest::run_on_engine_thread(jobq, [&]() { gen.reset(); gen.clear_prefix_cache(); eng.flush_expert_cache(); });
                            if (!flushed) std::fprintf(stderr, "serve: start self-test: the caches could not be emptied again; the first request finds them warm\n");
                        }
                        if (!open_port()) std::_Exit(2);
                        return;
                    }
                    std::fprintf(stderr, "serve: START SELF-TEST FAILED (start %d of %d): %s\n", selftest_attempt, selftest_attempts, r.why.c_str());
                    if (act == selftest::Action::GiveUp) {
                        std::fprintf(stderr, "serve: the self-test failed %d times in a row: the card or its driver is not working; the program ends (STARLIGHT_FN_SELFTEST=0 starts without the self-test, STARLIGHT_FN_SELFTEST_TRIES=N changes the number of starts)\n", selftest_attempts);
                        std::fflush(stderr);
                        std::_Exit(3);
                    }
                    std::fprintf(stderr, "serve: the program starts itself again (start %d of %d): the first answer of a start faults the card about one start in three on this card, see results/amd/flash_7900_first_request_fault_2026-11-27\n",
                                 selftest_attempt + 1, selftest_attempts);
                    std::fflush(stderr);
                    vclient.reset();
                    char next[16];
                    std::snprintf(next, sizeof next, "%d", selftest_attempt + 1);
                    ::setenv("STARLIGHT_FN_SELFTEST_ATTEMPT", next, 1);
                    if (DIR* d = ::opendir("/proc/self/fd")) {
                        while (const dirent* e = ::readdir(d)) { const int fd = std::atoi(e->d_name); if (fd > 2) ::fcntl(fd, F_SETFD, FD_CLOEXEC); }
                        ::closedir(d);
                    }
                    std::vector<char*> av;
                    for (const std::string& w : start_words) av.push_back(const_cast<char*>(w.c_str()));
                    av.push_back(nullptr);
                    ::execv("/proc/self/exe", av.data());
                    std::fprintf(stderr, "serve: the program could not start itself again (%s); it ends\n", std::strerror(errno));
                    std::fflush(stderr);
                    std::_Exit(4);
                });
            } else if (!open_port()) {
                return 2;
            }
        }
#endif
        std::mt19937_64 serve_seed_rng{std::random_device{}()};
        starlight::flash_next::hostprobe::Watch host_watch;
        if (serve_port > 0) host_watch.start();
#if defined(STARLIGHT_FN_SERVE)
        if (serve_port > 0 && lanes > 1) {
            starlight::flash_next::MultichatServeParams mc;
            mc.lanes = lanes;
            mc.max_ctx = max_ctx;
            mc.prefill_chunk = prefill_chunk;
            mc.spec_k = spec_k;
            mc.use_mtp = use_mtp;
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
            mc.use_df = use_df;
#endif
            mc.gate_default_on = gate_default_on;
            mc.gate_default_force = gate_default_force;
            mc.adapt_on = use_mtp && (adapt_env && adapt_env[0] == '1');
            mc.copy_default_min = copy_default_min;
            mc.copy_default_k = copy_default_k;
            mc.draft_tau_default = draft_tau_default;
            mc.spec_keep_p = spec_keep_p;
            mc.min_new = xo.min_new;
            mc.idle_lane_ttl_s = idle_lane_ttl_s;
            std::fprintf(stderr, "serve: multi-chat mode ON (%d on-card lanes, piece <= %d tokens)\n", lanes, std::min(1024, prefill_chunk > 0 ? prefill_chunk : 1024));
            starlight::flash_next::run_multichat_serve_loop(eng, gen, tok, jobq, engine_busy, serve_seed_rng, mc, &host_watch);
            return 0;
        }
#endif
        if (serve_port > 0) {
            const std::uint32_t pc = static_cast<std::uint32_t>(std::max(64, std::min(1024, prefill_chunk > 0 ? prefill_chunk : 1024)));
            std::fprintf(stderr,
                         "serve: scheduler config: path=single-chat pieces=none prefill_chunk=%u adaptive_caps=off\n",
                         pc);
        }
        for (;;) {
        std::shared_ptr<serve::Job> job_hold;
        serve::Job* sjob = nullptr;
        if (serve_port > 0) {
            job_hold = jobq.pop();
            if (!job_hold) break;
            sjob = job_hold.get();
            if (sjob->task) {
                sjob->task();
                continue;
            }
            if (sjob->cancelled.load()) {
                serve::Usage u;
                u.finish = "cancelled";
                sjob->finish(u);
                continue;
            }
            ids = tok.encode(sjob->prompt_text);
            if (static_cast<int>(ids.size()) >= max_ctx) {
                sjob->fail(400, "This model's maximum context length is " + std::to_string(max_ctx) + " tokens. However, your messages resulted in " + std::to_string(ids.size()) + " tokens. Please reduce the length of the messages.");
                continue;
            }
            n_new = std::min(sjob->max_tokens, max_ctx - static_cast<int>(ids.size()));
            so = SamplerOptions{};
            so.temperature = sjob->temperature;
            so.top_k = sjob->top_k;
            so.top_p = sjob->top_p;
            so.presence_penalty = sjob->temperature > 0.f ? sjob->presence_penalty : 0.f;
            so.seed = sjob->seed_set ? sjob->seed : static_cast<std::uint64_t>(serve_seed_rng());
            spec_gate.set_enabled(use_mtp && (sjob->gate_mode >= 0 ? sjob->gate_mode > 0 : gate_default_on));
            spec_gate.set_force(sjob->gate_mode >= 0 ? sjob->gate_mode == 2 : gate_default_force);
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
            if (use_df) spec_gate.set_enabled(false);
#endif
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
            if (use_loop1) spec_gate.set_enabled(false);
#endif
            spec_gate.set_kmax(sjob->gate_mode >= 10 ? std::min(sjob->gate_mode - 10, std::min(spec_k, k::kMaxT - 1)) : std::min(spec_k, k::kMaxT - 1));
            depth_fixed = sjob->depth_fixed;
            copy_lmin = sjob->copy_min >= 0 ? sjob->copy_min : copy_default_min;
            copy_kmax = sjob->copy_k > 0 ? std::min(sjob->copy_k, k::kMaxT - 1) : copy_default_k;
            eng.set_pf_depth(sjob->pf_depth);
            eng.set_pf_n(sjob->pf_n);
            draft_tau = sjob->dtau_pct > 0 ? std::max(0.2f, std::min(2.0f, static_cast<float>(sjob->dtau_pct) / 100.f)) : draft_tau_default;
        }
        const starlight::flash_next::hostprobe::Snap hs0 = sjob ? host_watch.snap() : starlight::flash_next::hostprobe::Snap();
        struct ReqScope {
            starlight::flash_next::hostprobe::Watch& w;
            bool on;
            std::atomic<bool>& busy;
            ReqScope(starlight::flash_next::hostprobe::Watch& w_, bool on_, std::atomic<bool>& b_) : w(w_), on(on_), busy(b_) { if (on) { w.request_begin(); busy.store(true); } }
            ~ReqScope() { if (on) { busy.store(false); w.request_end(); } }
        } req_scope(host_watch, sjob != nullptr, engine_busy);
        try {
        if (static_cast<int>(ids.size()) + n_new > max_ctx) {
            std::fprintf(stderr, "prompt (%zu tokens) + n (%d) exceeds --max-ctx %d\n", ids.size(), n_new, max_ctx);
            return 2;
        }
        std::fprintf(stderr, "prompt: %zu tokens:", ids.size());
        for (std::size_t i = 0; i < std::min<std::size_t>(ids.size(), 24); ++i) std::fprintf(stderr, " %d", ids[i]);
        std::fprintf(stderr, "%s\n", ids.size() > 24 ? " ..." : "");

        std::vector<std::int32_t> prompt_ids(ids.begin(), ids.end());
        if (score) {
            const int n = static_cast<int>(prompt_ids.size());
            const int V = eng.config().vocab;
            const int first = score_first_position(score_from, n);
            const int score_digits = std::getenv("STARLIGHT_FN_SCORE_DIGITS") ? std::atoi(std::getenv("STARLIGHT_FN_SCORE_DIGITS")) : 0;
            if (score_fast) {
                auto tp_score_finish = [&] {
                };
                struct Seq {
                    int first = 0;
                    std::vector<std::int32_t> ids;
                };
                std::vector<Seq> seqs;
                if (!seqs_text.empty()) {
                    std::istringstream is(seqs_text);
                    std::string line;
                    while (std::getline(is, line)) {
                        if (line.empty()) continue;
                        const std::size_t semi = line.find(';');
                        Seq s;
                        if (semi != std::string::npos) s.first = std::atoi(line.substr(0, semi).c_str());
                        for (std::size_t p = semi == std::string::npos ? line.size() : semi + 1; p <= line.size();) {
                            std::size_t q = line.find(',', p);
                            if (q == std::string::npos) q = line.size();
                            if (q > p) s.ids.push_back(std::atoi(line.substr(p, q - p).c_str()));
                            p = q + 1;
                        }
                        if (semi == std::string::npos || s.ids.size() < 2 || s.first < 0 || s.first > static_cast<int>(s.ids.size()) - 2 || static_cast<int>(s.ids.size()) > max_ctx) {
                            std::fprintf(stderr, "--ids-file: sequence %zu (%zu tokens, first %d, --max-ctx %d) must read `first;id,id,...` with >= 2 ids, 0 <= first <= n-2, n <= --max-ctx\n", seqs.size(), s.ids.size(),
                                         s.first, max_ctx);
                            return 2;
                        }
                        seqs.push_back(std::move(s));
                    }
                } else {
                    if (n < 2) {
                        std::fprintf(stderr, "--score-fast needs at least two tokens\n");
                        return 2;
                    }
                    seqs.push_back({std::min(first, n - 2), prompt_ids});
                }
                std::vector<std::vector<float>> img_rows;
                std::vector<Engine::ImageSpan> img_spans;
                if (!score_imgs.empty()) {
                    if (seqs.size() != 1) {
                        std::fprintf(stderr, "--score-image-span scores ONE text twice (with the picture, then plain): it does not combine with an --ids-file of several sequences\n");
                        return 2;
                    }
                    const int Dm = eng.config().D, text_n = static_cast<int>(seqs[0].ids.size());
                    int prev_end = 0;
                    for (const ScoreImg& si : score_imgs) {
                        const int rows_n = si.nx * si.ny;
                        if (si.begin < prev_end || si.begin + rows_n > text_n - 1) {
                            std::fprintf(stderr, "--score-image-span: the span %d..%d must lie after the previous one and inside the text (%d tokens, the last one is only a target)\n", si.begin, si.begin + rows_n - 1, text_n);
                            return 2;
                        }
                        prev_end = si.begin + rows_n;
                        std::vector<float> rows(static_cast<std::size_t>(rows_n) * static_cast<std::size_t>(Dm));
                        const double amp = si.rms * std::sqrt(3.0);
                        for (std::size_t e = 0; e < rows.size(); ++e) {
                            std::uint64_t z = si.seed + 0x9E3779B97F4A7C15ull * (static_cast<std::uint64_t>(e) + 1);
                            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                            z ^= z >> 31;
                            const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
                            rows[e] = static_cast<float>((2.0 * u - 1.0) * amp);
                        }
                        img_rows.push_back(std::move(rows));
                        img_spans.push_back(Engine::ImageSpan{si.begin, rows_n, si.nx, si.ny, img_rows.back().data()});
                    }
                    seqs.push_back(seqs[0]);
                    std::fprintf(stderr, "score-image: %zu test picture(s), %d image rows, in sequence 0 of 2 (sequence 1 is the same text plain)\n", img_spans.size(),
                                 static_cast<int>(std::accumulate(img_spans.begin(), img_spans.end(), 0, [](int acc, const Engine::ImageSpan& sp) { return acc + sp.n; })));
                }
                struct RefFile {
                    int K = 0;
                    std::vector<std::int32_t> rows, ids;
                    std::vector<float> lp;
                } rf;
                if (!kl_ref_path.empty()) {
                    std::ifstream f(kl_ref_path, std::ios::binary);
                    char magic[8] = {};
                    std::int32_t K = 0, nseq = 0;
                    f.read(magic, 8);
                    f.read(reinterpret_cast<char*>(&K), 4);
                    f.read(reinterpret_cast<char*>(&nseq), 4);
                    if (!f || std::memcmp(magic, "FNKLREF1", 8) != 0 || K < 1 || K > k::kTopkMax || nseq != static_cast<int>(seqs.size())) {
                        std::fprintf(stderr, "--kl-ref %s: not a KL reference of %zu sequences (magic/K/count)\n", kl_ref_path.c_str(), seqs.size());
                        return 2;
                    }
                    rf.K = K;
                    rf.rows.resize(nseq);
                    f.read(reinterpret_cast<char*>(rf.rows.data()), 4 * std::size_t(nseq));
                    std::size_t total = 0;
                    for (int si = 0; si < nseq; ++si) {
                        total += static_cast<std::size_t>(rf.rows[si]);
                        if (rf.rows[si] != static_cast<int>(seqs[si].ids.size()) - 1 - seqs[si].first) {
                            std::fprintf(stderr, "--kl-ref %s: sequence %d has %d reference rows, this run scores %d\n", kl_ref_path.c_str(), si, rf.rows[si], static_cast<int>(seqs[si].ids.size()) - 1 - seqs[si].first);
                            return 2;
                        }
                    }
                    rf.ids.resize(total * K);
                    rf.lp.resize(total * K);
                    f.read(reinterpret_cast<char*>(rf.ids.data()), 4 * rf.ids.size());
                    f.read(reinterpret_cast<char*>(rf.lp.data()), 4 * rf.lp.size());
                    if (!f) {
                        std::fprintf(stderr, "--kl-ref %s: truncated\n", kl_ref_path.c_str());
                        return 2;
                    }
                }
                const bool want_save = !kl_save_path.empty(), want_ref = !kl_ref_path.empty();
                if (want_save && (kl_k < 1 || kl_k > k::kTopkMax)) {
                    std::fprintf(stderr, "--kl-k must lie in 1 .. %d\n", k::kTopkMax);
                    return 2;
                }
                std::vector<std::vector<Generator::ScoreRow>> all_rows(seqs.size());
                std::vector<Generator::KlRef> saved(seqs.size());
                double sc_s = 0;
                long long tokens_total = 0, rows_total = 0;
                std::size_t ref_off = 0;
                for (std::size_t si = 0; si < seqs.size(); ++si) {
                    if (si > 0) gen.reset();
                    const int n_i = static_cast<int>(seqs[si].ids.size());
                    Generator::KlRef ref;
                    if (want_ref) {
                        const std::size_t m = static_cast<std::size_t>(rf.rows[si]), K = static_cast<std::size_t>(rf.K);
                        ref.K = rf.K;
                        ref.ids.assign(rf.ids.begin() + ref_off * K, rf.ids.begin() + (ref_off + m) * K);
                        ref.lp.assign(rf.lp.begin() + ref_off * K, rf.lp.begin() + (ref_off + m) * K);
                        ref_off += m;
                    }
                    saved[si].K = kl_k;
                    if (!img_spans.empty()) {
                        if (si == 0) eng.set_images(img_spans);
                        else eng.clear_images();
                    }
                    const auto t_sc = std::chrono::steady_clock::now();
                    gen.score_chunked(seqs[si].ids.data(), n_i, seqs[si].first, tok.domain(), all_rows[si], want_save ? &saved[si] : nullptr, want_ref ? &ref : nullptr);
                    sc_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sc).count();
                    tokens_total += n_i;
                    rows_total += static_cast<long long>(all_rows[si].size());
                }
                std::fprintf(stderr, "score-fast: %zu sequence(s), %lld tokens through the chunk path in %.1f s (%.0f tok/s), %lld positions scored\n", seqs.size(), tokens_total, sc_s,
                             tokens_total / std::max(sc_s, 1e-9), rows_total);
                if (want_save) {
                    std::ofstream f(kl_save_path, std::ios::binary);
                    const std::int32_t K = kl_k, nseq = static_cast<std::int32_t>(seqs.size());
                    f.write("FNKLREF1", 8);
                    f.write(reinterpret_cast<const char*>(&K), 4);
                    f.write(reinterpret_cast<const char*>(&nseq), 4);
                    for (const auto& r : all_rows) {
                        const std::int32_t m = static_cast<std::int32_t>(r.size());
                        f.write(reinterpret_cast<const char*>(&m), 4);
                    }
                    for (const auto& s : saved) f.write(reinterpret_cast<const char*>(s.ids.data()), static_cast<std::streamsize>(4 * s.ids.size()));
                    for (const auto& s : saved) f.write(reinterpret_cast<const char*>(s.lp.data()), static_cast<std::streamsize>(4 * s.lp.size()));
                    if (!f) {
                        std::fprintf(stderr, "--kl-save %s: write failed\n", kl_save_path.c_str());
                        return 2;
                    }
                    std::fprintf(stderr, "kl-save: %lld rows x K=%d -> %s\n", rows_total, kl_k, kl_save_path.c_str());
                }
                if (!score_out_path.empty()) {
                    std::ofstream f(score_out_path, std::ios::binary);
                    for (std::size_t si = 0; si < seqs.size(); ++si)
                        for (std::size_t i = 0; i < all_rows[si].size(); ++i) {
                            const auto& r = all_rows[si][i];
                            const std::int32_t nxt = seqs[si].ids[static_cast<std::size_t>(seqs[si].first) + i + 1];
                            f.write(reinterpret_cast<const char*>(&r.nll), 4);
                            f.write(reinterpret_cast<const char*>(&r.p1), 4);
                            f.write(reinterpret_cast<const char*>(&r.top1), 4);
                            f.write(reinterpret_cast<const char*>(&nxt), 4);
                            f.write(reinterpret_cast<const char*>(&r.kl), 4);
                            f.write(reinterpret_cast<const char*>(&r.dp0), 4);
                        }
                    if (!f) {
                        std::fprintf(stderr, "--score-out %s: write failed\n", score_out_path.c_str());
                        return 2;
                    }
                }
                if (want_ref) {
                    double skl = 0, sdp = 0, sdp2 = 0, same = 0;
                    long long cnt = 0;
                    std::size_t roff = 0;
                    for (std::size_t si = 0; si < seqs.size(); ++si) {
                        for (std::size_t i = 0; i < all_rows[si].size(); ++i) {
                            const auto& r = all_rows[si][i];
                            skl += r.kl;
                            sdp += r.dp0;
                            sdp2 += double(r.dp0) * r.dp0;
                            same += r.top1 == rf.ids[(roff + i) * rf.K];
                            ++cnt;
                        }
                        roff += all_rows[si].size();
                    }
                    std::fprintf(stderr, "kl-vs-reference: %lld rows, mean KL %.6f nats, same top-1 as the reference %.2f %%, mean dp(top1) %+.5f, rms dp(top1) %.5f\n", cnt, skl / cnt, 100.0 * same / cnt, sdp / cnt,
                                 std::sqrt(sdp2 / cnt));
                }
                if (!seqs_text.empty()) {
                    for (std::size_t si = 0; si < seqs.size(); ++si) {
                        double s = 0;
                        for (const auto& r : all_rows[si]) s += r.nll;
                        std::printf("seq %zu: %zu tokens, first %d, %zu positions, mean NLL %.4f\n", si, seqs[si].ids.size(), seqs[si].first, all_rows[si].size(), s / std::max<std::size_t>(all_rows[si].size(), 1));
                    }
                    tp_score_finish();
                    return 0;
                }
                const int first_fast = seqs[0].first;
                const std::vector<Generator::ScoreRow>& srows = all_rows[0];
                double sum_nll = 0, sum_top1 = 0;
                int counted = 0;
                std::printf("%4s %-18s %8s  %-18s %7s\n", "pos", "next token (given)", "NLL", "model top-1", "p(top1)");
                for (int t = first_fast; t + 1 < n; ++t) {
                    const auto& r = srows[std::size_t(t - first_fast)];
                    const int nxt = prompt_ids[t + 1];
                    const double nll = r.nll;
                    sum_nll += nll;
                    sum_top1 += r.top1 == nxt;
                    ++counted;
                    auto esc = [](std::string s) { for (auto& ch : s) if (ch == '\n') ch = '~'; return s; };
                    if (score_digits > 0)
                        std::printf("%4d %-18s %.*f  %-18s %.*f  id %d\n", t + 1, esc(tok.decode_token(nxt)).c_str(), score_digits, nll, esc(tok.decode_token(r.top1)).c_str(), score_digits, double(r.p1), r.top1);
                    else
                        std::printf("%4d %-18s %8.3f  %-18s %7.3f\n", t + 1, esc(tok.decode_token(nxt)).c_str(), nll, esc(tok.decode_token(r.top1)).c_str(), double(r.p1));
                }
                std::printf("scored %d positions: mean NLL %.3f nats (perplexity %.2f), top-1 agreement %.1f%%\n", counted, sum_nll / counted, std::exp(sum_nll / counted), 100.0 * sum_top1 / counted);
                tp_score_finish();
                return 0;
            }
            std::vector<float> all;
            if (first > 0) gen.feed(prompt_ids.data(), first);
            for (int p0 = first; p0 < n; p0 += score_chunk) gen.feed(prompt_ids.data() + p0, std::min(score_chunk, n - p0), &all);
            double sum_nll = 0, sum_top1 = 0;
            int counted = 0;
            std::printf("%4s %-18s %8s  %-18s %7s\n", "pos", "next token (given)", "NLL", "model top-1", "p(top1)");
            for (int t = first; t + 1 < n; ++t) {
                const float* lg = &all[std::size_t(t - first) * V];
                double mx = -1e30;
                for (int v = 0; v < tok.domain(); ++v) mx = std::max<double>(mx, lg[v]);
                double z = 0;
                int best = 0;
                for (int v = 0; v < tok.domain(); ++v) {
                    z += std::exp(double(lg[v]) - mx);
                    if (lg[v] > lg[best]) best = v;
                }
                const int nxt = prompt_ids[t + 1];
                const double nll = -(double(lg[nxt]) - mx - std::log(z));
                const double p1 = std::exp(double(lg[best]) - mx) / z;
                sum_nll += nll;
                sum_top1 += best == nxt;
                ++counted;
                auto esc = [](std::string s) { for (auto& ch : s) if (ch == '\n') ch = '~'; return s; };
                if (score_digits > 0)
                    std::printf("%4d %-18s %.*f  %-18s %.*f  id %d lg %.6f\n", t + 1, esc(tok.decode_token(nxt)).c_str(), score_digits, nll, esc(tok.decode_token(best)).c_str(), score_digits, p1, best, double(lg[nxt]));
                else
                    std::printf("%4d %-18s %8.3f  %-18s %7.3f\n", t + 1, esc(tok.decode_token(nxt)).c_str(), nll, esc(tok.decode_token(best)).c_str(), p1);
            }
            std::printf("scored %d positions: mean NLL %.3f nats (perplexity %.2f), top-1 agreement %.1f%%\n", counted, sum_nll / counted, std::exp(sum_nll / counted), 100.0 * sum_top1 / counted);
            return 0;
        }
        if (mtp_probe > 0) {
            if (!eng.mtp_loaded()) {
                std::fprintf(stderr, "--mtp-probe needs --mtp FILE\n");
                return 2;
            }
            const int n = static_cast<int>(prompt_ids.size());
            const int V = eng.config().vocab, S = eng.config().stream_elems();
            const int depth = std::max(1, std::min(mtp_depth, 4));
            auto pick = [&](const float* lg) {
                int best = -1;
                for (int v = 0; v < std::min(tok.domain(), V); ++v)
                    if (tok.valid(v) && (best < 0 || lg[v] > lg[best])) best = v;
                return best;
            };
            const auto t_h0 = std::chrono::steady_clock::now();
            std::vector<int> first_tok;
            for (int s0 = 0; s0 < n; s0 += 8) {
                const int T = std::min(8, n - s0);
                const float* lg = gen.feed_window(prompt_ids.data() + s0, T);
                for (int j = 0; j < T; ++j) {
                    if (s0 + j + 1 < n) {
                        eng.mtp_stash(gen.window_streams() + std::size_t(j) * S);
                        eng.mtp_step(prompt_ids[std::size_t(s0 + j + 1)], s0 + j, false);
                    }
                }
                if (s0 + T >= n) {
                    first_tok.push_back(pick(lg + std::size_t(T - 1) * V));
                    eng.mtp_stash(gen.window_streams() + std::size_t(T - 1) * S);
                }
            }
            const double hist_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h0).count();
            std::fprintf(stderr, "mtp probe: prompt %d tokens through the 8-token path + head history: %.1f ms\n", n, hist_ms);
            const float s_temp = so.temperature > 0.f ? so.temperature : 1.0f;
            const int s_topk = so.temperature > 0.f ? so.top_k : 20;
            const double s_topp = so.temperature > 0.f ? so.top_p : 0.95;
            auto processed = [&](const float* lg) {
                std::vector<int> idx;
                for (int v = 0; v < std::min(tok.domain(), V); ++v)
                    if (tok.valid(v)) idx.push_back(v);
                const int k = s_topk > 0 ? std::min<int>(s_topk, int(idx.size())) : int(idx.size());
                std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
                idx.resize(std::size_t(k));
                std::vector<double> p(static_cast<std::size_t>(k));
                double sum = 0;
                for (int j = 0; j < k; ++j) {
                    p[std::size_t(j)] = std::exp((double(lg[idx[std::size_t(j)]]) - double(lg[idx[0]])) / s_temp);
                    sum += p[std::size_t(j)];
                }
                double cum = 0;
                int keep = k;
                for (int j = 0; j < k; ++j) {
                    cum += p[std::size_t(j)] / sum;
                    if (cum >= s_topp) { keep = j + 1; break; }
                }
                double s2 = 0;
                for (int j = 0; j < keep; ++j) s2 += p[std::size_t(j)];
                std::vector<std::pair<int, double>> d;
                for (int j = 0; j < keep; ++j) d.emplace_back(idx[std::size_t(j)], p[std::size_t(j)] / s2);
                return d;
            };
            std::vector<std::vector<std::pair<int, double>>> row_dist;
            std::vector<int> gen_t;
            std::vector<std::vector<int>> chains;
            std::vector<std::vector<int>> tops;
            gen_t.push_back(first_tok[0]);
            double head_ms = 0;
            for (int step = 0; step < mtp_probe; ++step) {
                const int t = gen_t.back(), pos = n + step;
                std::vector<int> chain;
                std::vector<std::int32_t> top;
                const auto th = std::chrono::steady_clock::now();
                int d = eng.mtp_step(t, pos - 1, true, &top);
                chain.push_back(d);
                for (int k = 1; k < depth; ++k) {
                    d = eng.mtp_step(d, pos + k - 1, true);
                    chain.push_back(d);
                }
                head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th).count();
                chains.push_back(chain);
                tops.emplace_back(top.begin(), top.end());
                const float* lg = gen.feed_window(&t, 1);
                eng.mtp_stash(gen.window_streams());
                row_dist.push_back(processed(lg));
                gen_t.push_back(pick(lg));
                if (gen_t.back() < 0) break;
            }
            const int steps = static_cast<int>(chains.size());
            std::vector<int> hit(std::size_t(depth), 0), cum(std::size_t(depth), 0), seen(std::size_t(depth), 0);
            int top8 = 0, top2 = 0;
            for (int s1 = 0; s1 < steps; ++s1) {
                bool all = true;
                for (int k = 0; k < depth; ++k) {
                    const std::size_t idx = std::size_t(s1 + 1 + k);
                    if (idx >= gen_t.size()) break;
                    ++seen[std::size_t(k)];
                    const bool ok = chains[std::size_t(s1)][std::size_t(k)] == gen_t[idx];
                    hit[std::size_t(k)] += ok;
                    all = all && ok;
                    cum[std::size_t(k)] += all;
                }
                if (s1 + 1 < static_cast<int>(gen_t.size())) {
                    const auto& tp = tops[std::size_t(s1)];
                    top8 += std::find(tp.begin(), tp.end(), gen_t[std::size_t(s1 + 1)]) != tp.end();
                    top2 += std::find(tp.begin(), tp.begin() + std::min<std::size_t>(2, tp.size()), gen_t[std::size_t(s1 + 1)]) != tp.begin() + std::min<std::size_t>(2, tp.size());
                }
            }
            std::printf("MTP PROBE: %d chains, depth %d (conventions: STARLIGHT_FN_MTP_EH=%s NORM1=%s HNORM=%s)\n", steps, depth, std::getenv("STARLIGHT_FN_MTP_EH") ? std::getenv("STARLIGHT_FN_MTP_EH") : "0",
                        std::getenv("STARLIGHT_FN_MTP_NORM1") ? std::getenv("STARLIGHT_FN_MTP_NORM1") : "0", std::getenv("STARLIGHT_FN_MTP_HNORM") ? std::getenv("STARLIGHT_FN_MTP_HNORM") : "pooled");
            double tpc = 1.0;
            for (int k = 0; k < depth; ++k) {
                const double m = seen[std::size_t(k)] ? 100.0 * hit[std::size_t(k)] / seen[std::size_t(k)] : 0.0;
                const double c = seen[std::size_t(k)] ? 100.0 * cum[std::size_t(k)] / seen[std::size_t(k)] : 0.0;
                tpc += c / 100.0;
                std::printf("  draft %d: hit %5.1f %%   all of 1..%d right %5.1f %%   tokens/cycle with %d drafts %.2f\n", k + 1, m, k + 1, c, k + 1, tpc);
            }
            std::printf("  depth-1 top-2 %5.1f %%  top-8 %5.1f %%\n", steps ? 100.0 * top2 / steps : 0.0, steps ? 100.0 * top8 / steps : 0.0);
            {
                std::vector<double> acc(std::size_t(depth), 0.0);
                std::vector<int> cnt(std::size_t(depth), 0);
                for (int s1 = 0; s1 < steps; ++s1) {
                    double cumulative = 1.0;
                    for (int k = 0; k < depth; ++k) {
                        const std::size_t row = std::size_t(s1 + k);
                        if (row >= row_dist.size()) break;
                        double pd = 0;
                        for (const auto& [id, pr] : row_dist[row]) if (id == chains[std::size_t(s1)][std::size_t(k)]) pd = pr;
                        cumulative *= pd;
                        acc[std::size_t(k)] += cumulative;
                        ++cnt[std::size_t(k)];
                    }
                }
                std::printf("  SAMPLED estimate (T=%.2f top_k=%d top_p=%.2f):", s_temp, s_topk, s_topp);
                double stpc = 1.0;
                for (int k = 0; k < depth; ++k) {
                    const double c = cnt[std::size_t(k)] ? acc[std::size_t(k)] / cnt[std::size_t(k)] : 0.0;
                    stpc += c;
                    std::printf("  drafts 1..%d all accepted %.1f %% (tokens/cycle %.2f)%s", k + 1, 100.0 * c, stpc, k + 1 < depth ? ";" : "\n");
                }
            }
            const auto ms = eng.mtp_stats();
            std::printf("  head: %llu draft steps, %.2f ms per chain of %d (host wall incl. sync + top-8), %llu history rows\n", static_cast<unsigned long long>(ms.steps), steps ? head_ms / steps : 0.0, depth,
                        static_cast<unsigned long long>(ms.history));
            std::string txt;
            for (int i = 0; i < std::min<int>(48, int(gen_t.size())); ++i) txt += tok.decode_token(gen_t[std::size_t(i)]);
            for (auto& ch : txt) if (ch == '\n') ch = '~';
            std::printf("  generated text (first tokens): %s\n", txt.c_str());
            return 0;
        }
        auto fnv64 = [](const std::vector<float>& v) {
            std::uint64_t h = 1469598103934665603ULL;
            for (float f : v) {
                std::uint32_t u;
                std::memcpy(&u, &f, sizeof(u));
                h = (h ^ u) * 1099511628211ULL;
            }
            return h;
        };
        auto report_chunks = [&](const char* tag, const ChunkStats& a, const ChunkStats& b, const ChunkStats& pa = ChunkStats{}, const ChunkStats& pb = ChunkStats{}) {
            if (b.chunks == a.chunks) return;
            const double nl = double(b.layer_calls - a.layer_calls);
            std::fprintf(stderr,
                         "%s chunks: %llu x <=%d tokens; per layer call: %.1f expert groups = %.1f resident + %.1f filled into the cache + %.1f through the ring (%.1f MB over the link), %.1f batches; host ms: total %.0f = wait-ids %.0f + plan %.0f + stage-memcpy %.0f + issue %.0f + ple %.0f (of it waiting on the ahead gather %.0f) (+ rest)\n",
                         tag, static_cast<unsigned long long>(b.chunks - a.chunks), b.capacity, double(b.groups - a.groups) / nl, double(b.resident - a.resident) / nl, double(b.filled - a.filled) / nl,
                         double(b.streamed - a.streamed) / nl, double(b.streamed_bytes - a.streamed_bytes) / 1e6 / nl, double(b.batches - a.batches) / nl, b.ms_total - a.ms_total, b.ms_wait_ids - a.ms_wait_ids,
                         b.ms_plan - a.ms_plan, b.ms_stage - a.ms_stage, b.ms_issue - a.ms_issue, b.ms_ple - a.ms_ple, b.ms_ple_wait - a.ms_ple_wait);
            if (b.spec_staged > a.spec_staged)
                std::fprintf(stderr, "%s speculative layer buffer: per layer call %.1f experts staged ahead of the final router ids, %.1f of them named by it (%.0f %%); host ms in that phase %.0f\n", tag, double(b.spec_staged - a.spec_staged) / nl,
                             double(b.spec_used - a.spec_used) / nl, 100.0 * double(b.spec_used - a.spec_used) / double(b.spec_staged - a.spec_staged), b.ms_spec - a.ms_spec);
            if (b.pre_staged > a.pre_staged)
                std::fprintf(stderr, "%s layer-ahead prestage: per layer call %.1f experts DMA'd before the layer's routers ran, %.1f of them named by its final ids (%.0f %%)\n", tag, double(b.pre_staged - a.pre_staged) / nl,
                             double(b.pre_used - a.pre_used) / nl, 100.0 * double(b.pre_used - a.pre_used) / double(b.pre_staged - a.pre_staged));
            std::fprintf(stderr, "%s stage-copy time per blob (blobs <0.125 <0.25 <0.5 <1 <2 <4 <8 >=8 ms):", tag);
            for (int h = 0; h < 8; ++h) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(b.stage_hist[h] - a.stage_hist[h]));
            std::fprintf(stderr, "\n");
            if (b.ple_la_calls > a.ple_la_calls) {
                std::fprintf(stderr, "%s PLE gather ahead: %llu of %llu chunk passes found their rows gathered a pass ago (the PLE layer blocked %.0f ms)", tag, static_cast<unsigned long long>(b.ple_la_taken - a.ple_la_taken),
                             static_cast<unsigned long long>(b.ple_la_calls - a.ple_la_calls), b.ms_ple_wait - a.ms_ple_wait);
                if (pb.ple_la_calls > pa.ple_la_calls)
                    std::fprintf(stderr, "; rank 1: %llu of %llu (blocked %.0f ms)", static_cast<unsigned long long>(pb.ple_la_taken - pa.ple_la_taken), static_cast<unsigned long long>(pb.ple_la_calls - pa.ple_la_calls),
                                 pb.ms_ple_wait - pa.ms_ple_wait);
                std::fprintf(stderr, "\n");
            }
        };
        const ChunkStats ch0 = eng.chunk_stats();
        const ChunkStats pch0 = eng.peer_chunk_stats();
        auto t_pf0 = std::chrono::steady_clock::now();
        int cached_tokens = 0;
        int ckpt_mark = -1;
        if (sjob) {
            const std::vector<int> im = tok.encode("<|im_start|>");
            const int n_p = static_cast<int>(prompt_ids.size());
            if (im.size() == 1)
                for (int i = n_p - 1; i > 0 && i >= n_p - 16; --i)
                    if (prompt_ids[static_cast<std::size_t>(i)] == im[0]) {
                        ckpt_mark = i;
                        break;
                    }
        }
        std::vector<Engine::ImageSpan> img_spans;
        std::vector<std::int32_t> cache_keys;
        if (sjob) {
            eng.clear_images();
            if (!sjob->images.empty()) {
                const std::vector<int> padv = tok.encode(serve::kImagePad);
                if (padv.size() != 1) throw std::runtime_error("the tokenizer has no single image placeholder token");
                const std::int32_t pad = padv[0];
                std::vector<std::pair<int, int>> runs;
                const int n_p = static_cast<int>(prompt_ids.size());
                for (int i = 0; i < n_p;) {
                    if (prompt_ids[static_cast<std::size_t>(i)] != pad) {
                        ++i;
                        continue;
                    }
                    int j = i;
                    while (j < n_p && prompt_ids[static_cast<std::size_t>(j)] == pad) ++j;
                    runs.emplace_back(i, j - i);
                    i = j;
                }
                bool match = runs.size() == sjob->images.size();
                for (std::size_t k = 0; match && k < runs.size(); ++k) match = runs[k].second == sjob->images[k]->n;
                if (!match) {
                    sjob->fail(400, "the picture placeholders in the prompt do not match the pictures sent (does a message contain the literal text <|image_pad|>?)");
                    continue;
                }
                cache_keys = prompt_ids;
                for (std::size_t k = 0; k < runs.size(); ++k) {
                    const serve::ImageEmb& im = *sjob->images[k];
                    img_spans.push_back(Engine::ImageSpan{runs[k].first, im.n, im.nx, im.ny, im.rows.data()});
                    for (int r = 0; r < im.n; ++r) {
                        std::uint64_t z = im.key + 0x9E3779B97F4A7C15ull * (static_cast<std::uint64_t>(r) + 1);
                        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                        z ^= z >> 31;
                        cache_keys[static_cast<std::size_t>(runs[k].first + r)] = static_cast<std::int32_t>(0x40000000u | static_cast<std::uint32_t>(z & 0x3FFFFFFFu));
                    }
                }
                eng.set_images(img_spans);
                std::fprintf(stderr, "serve: %zu picture(s) in the prompt: %zu image rows at positions", img_spans.size(), static_cast<std::size_t>(std::accumulate(img_spans.begin(), img_spans.end(), 0, [](int a, const Engine::ImageSpan& s2) { return a + s2.n; })));
                for (const auto& sp : img_spans) std::fprintf(stderr, " %d..%d (%d x %d)", sp.begin, sp.begin + sp.n - 1, sp.nx, sp.ny);
                std::fprintf(stderr, "\n");
            }
        }
        const std::vector<float>* logits = nullptr;
        {
            struct CancelScope {
                Generator& g;
                CancelScope(Generator& g_, const std::atomic<bool>* f) : g(g_) { g.set_cancel(f); }
                ~CancelScope() { g.set_cancel(nullptr); }
            } cancel_scope(gen, sjob ? &sjob->cancelled : nullptr);
            logits = sjob ? &gen.feed_cached(cache_keys.empty() ? prompt_ids.data() : cache_keys.data(), static_cast<int>(prompt_ids.size()), ckpt_mark, cache_keys.empty() ? nullptr : prompt_ids.data())
                          : &gen.feed(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
        }
        const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        if (sjob) {
            cached_tokens = std::max(0, gen.prefix_stats().restored_pos);
            const int done = static_cast<int>(prompt_ids.size()) - cached_tokens;
            std::fprintf(stderr, "serve: prefill %zu tokens, %d restored from the prefix cache, %d prefilled in %.1f ms (%.2f tok/s)\n", prompt_ids.size(), cached_tokens, done, pf_ms, pf_ms > 0 ? 1000.0 * done / pf_ms : 0.0);
            std::fprintf(stderr, "serve: prefix cache holds %d checkpoints = %.0f MiB of host memory (%d dropped as redundant by this request), %d older sequences stashed\n",
                         gen.prefix_stats().checkpoints, gen.prefix_stats().mib, gen.prefix_stats().dropped, gen.prefix_stats().stashed);
            host_watch.note("prefill", hs0);
            if (gen.prefix_stats().stash != 0)
                std::fprintf(stderr, "serve: stash %s in %.0f ms (%d sequences held)\n", gen.prefix_stats().stash == 2 ? "swap-in" : "saved the old sequence", gen.prefix_stats().stash_ms, gen.prefix_stats().stashed);
        } else {
            std::fprintf(stderr, "prefill (cold): %zu tokens in %.1f ms (%.2f tok/s)\n", prompt_ids.size(), pf_ms, 1000.0 * prompt_ids.size() / pf_ms);
            std::fprintf(stderr, "prefill logits fnv64 %016llx\n", static_cast<unsigned long long>(fnv64(*logits)));
        }
        report_chunks("prefill", ch0, eng.chunk_stats(), pch0, eng.peer_chunk_stats());
        if (const char* kh = std::getenv("STARLIGHT_FN_KV_HASH"); kh && kh[0] && kh[0] != '0') {
            const int nh = std::max(0, static_cast<int>(prompt_ids.size()) - 16);
            if (nh > 0) {
                std::vector<std::uint8_t> kb(eng.kv_stash_bytes(nh));
                eng.kv_export(nh, kb.data());
                std::uint64_t kh64 = 1469598103934665603ULL;
                for (const std::uint8_t b : kb) kh64 = (kh64 ^ b) * 1099511628211ULL;
                std::fprintf(stderr, "kv_hash: fnv64 %016llx rows %d bytes %zu\n", static_cast<unsigned long long>(kh64), nh, kb.size());
            }
        }
        if (!sjob) {
        if (const char* rp = std::getenv("STARLIGHT_FN_PREFILL_REPEAT")) {
            const std::vector<float> first = *logits;
            const std::uint64_t h0 = fnv64(first);
            const int reps = std::atoi(rp);
            int differ = 0;
            const bool cold_rep = [] {
                const char* e = std::getenv("STARLIGHT_FN_PREFILL_REPEAT_COLD");
                return e && e[0] && e[0] != '0';
            }();
            for (int r = 0; r < reps; ++r) {
                gen.reset();
                if (cold_rep) eng.flush_expert_cache();
                const auto t_r = std::chrono::steady_clock::now();
                logits = &gen.feed(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
                const double ms_r = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r).count();
                const bool same = fnv64(*logits) == h0;
                differ += same ? 0 : 1;
                double dmax = 0;
                for (std::size_t i = 0; i < first.size() && i < logits->size(); ++i) dmax = std::max(dmax, double(std::fabs(first[i] - (*logits)[i])));
                std::fprintf(stderr, "prefill repeat %d: %.1f ms, logits fnv64 %016llx %s the cold prefill's; max |dlogit| %.3g\n", r, ms_r, static_cast<unsigned long long>(fnv64(*logits)), same ? "==" : "!=", dmax);
            }
            std::fprintf(stderr, "prefill repeat: %d of %d differ from the cold prefill\n", differ, reps);
        }
        if (xo.prefix_ext > 0 && static_cast<int>(prompt_ids.size()) > xo.prefix_ext + 16) {
            const std::vector<float> cold = *logits;
            const int n_all = static_cast<int>(prompt_ids.size()), n_pre = n_all - xo.prefix_ext;
            auto argmax = [](const std::vector<float>& v) { return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin()); };
            auto compare = [&](const char* tag, const std::vector<float>& a) {
                double dmax = 0, cmax = 0;
                for (std::size_t i = 0; i < cold.size(); ++i) {
                    dmax = std::max(dmax, std::fabs(double(a[i]) - double(cold[i])));
                    cmax = std::max(cmax, std::fabs(double(cold[i])));
                }
                std::fprintf(stderr, "%s: logits fnv64 %016llx %s the cold prefill's; argmax %d vs %d; max |dlogit| %.3g (largest cold logit %.3g)\n", tag, static_cast<unsigned long long>(fnv64(a)),
                             fnv64(a) == fnv64(cold) ? "==" : "!=", argmax(a), argmax(cold), dmax, cmax);
            };
            gen.clear_prefix_cache();
            auto t1 = std::chrono::steady_clock::now();
            gen.feed_cached(prompt_ids.data(), n_pre);
            const double seed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            std::fprintf(stderr, "prefix seed: %d tokens in %.1f ms (%.2f tok/s) -> %d checkpoints, %.0f MiB of host memory\n", n_pre, seed_ms, 1000.0 * n_pre / seed_ms, gen.prefix_stats().checkpoints, gen.prefix_stats().mib);
            auto t2 = std::chrono::steady_clock::now();
            const std::vector<float>& ext = gen.feed_cached(prompt_ids.data(), n_all);
            const double ext_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
            std::fprintf(stderr, "prefix extend: %d tokens, restored the checkpoint at %d (common prefix %d), prefilled the rest in %.1f ms (cold prefill of all %d: %.1f ms; %.1fx)\n", n_all, gen.prefix_stats().restored_pos,
                         gen.prefix_stats().common, ext_ms, n_all, pf_ms, pf_ms / ext_ms);
            compare("prefix extend", ext);
            {
                const std::vector<float> ext_copy = ext;
                gen.reset();
                gen.feed(prompt_ids.data(), n_pre);
                const std::vector<float>& two = gen.feed(prompt_ids.data() + n_pre, xo.prefix_ext);
                std::fprintf(stderr, "prefix restore exactness: seed + restore + extend %s two plain feeds with the same split (fnv64 %016llx vs %016llx)\n", fnv64(two) == fnv64(ext_copy) ? "==" : "!=",
                             static_cast<unsigned long long>(fnv64(ext_copy)), static_cast<unsigned long long>(fnv64(two)));
                gen.clear_prefix_cache();
                gen.feed_cached(prompt_ids.data(), n_pre);
                gen.feed_cached(prompt_ids.data(), n_all);
            }
            if (xo.prefix_side > 0) {
                const int ns = std::min(xo.prefix_side, n_all);
                std::vector<std::int32_t> side(prompt_ids.rbegin(), prompt_ids.rbegin() + ns);
                auto decode_chain = [&](const std::vector<float>& first, int nd) {
                    std::vector<float> cur = first;
                    std::uint64_t h = 0;
                    for (int w = 0; w < nd; ++w) {
                        const std::int32_t t = static_cast<std::int32_t>(std::max_element(cur.begin(), cur.end()) - cur.begin());
                        cur = gen.feed(&t, 1);
                        h = h * 1099511628211ull + fnv64(cur);
                    }
                    return h;
                };
                gen.clear_prefix_cache();
                gen.feed_cached(prompt_ids.data(), n_pre);
                auto tr = std::chrono::steady_clock::now();
                const std::vector<float> ref = gen.feed_cached(prompt_ids.data(), n_all);
                const double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                const int ref_rp = gen.prefix_stats().restored_pos;
                const std::uint64_t ref_chain = decode_chain(ref, 8);
                gen.clear_prefix_cache();
                gen.feed_cached(prompt_ids.data(), n_pre);
                auto ts = std::chrono::steady_clock::now();
                gen.feed_cached(side.data(), ns);
                const double side_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                const int side_stash = gen.prefix_stats().stash, held = gen.prefix_stats().stashed;
                auto tg = std::chrono::steady_clock::now();
                const std::vector<float> got = gen.feed_cached(prompt_ids.data(), n_all);
                const double got_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg).count();
                const int got_rp = gen.prefix_stats().restored_pos, got_swap = gen.prefix_stats().stash;
                const double swap_ms = gen.prefix_stats().stash_ms;
                const std::uint64_t got_chain = decode_chain(got, 8);
                const bool same = fnv64(got) == fnv64(ref), chain_same = got_chain == ref_chain;
                std::fprintf(stderr, "prefix side: a side request of %d tokens took %.1f ms (stash %d, %d held); the conversation again restored at %d (undisturbed cache: %d) in %.1f ms (undisturbed: %.1f ms, cold prefill of all %d: %.1f ms; stash swap %d took %.1f ms)\n",
                             ns, side_ms, side_stash, held, got_rp, ref_rp, got_ms, ref_ms, n_all, pf_ms, got_swap, swap_ms);
                std::fprintf(stderr, "prefix side: logits %s the undisturbed cache's (fnv64 %016llx vs %016llx); decode chain after it %s (%016llx vs %016llx)\n", same ? "==" : "!=", static_cast<unsigned long long>(fnv64(got)),
                             static_cast<unsigned long long>(fnv64(ref)), chain_same ? "==" : "!=", static_cast<unsigned long long>(got_chain), static_cast<unsigned long long>(ref_chain));
                std::fprintf(stderr, "prefix side verdict: %s\n", (same && chain_same && got_rp == ref_rp && got_rp >= 0 && got_swap == 2 && side_stash == 1) ? "GREEN" : "RED");
                if (xo.prefix_side_cycles > 0) {
                    auto rss_mib = [] {
                        std::ifstream f("/proc/self/status");
                        std::string line;
                        while (std::getline(f, line))
                            if (line.compare(0, 6, "VmRSS:") == 0) return std::atol(line.c_str() + 6) / 1024;
                        return 0L;
                    };
                    const long rss0 = rss_mib();
                    int bad = 0, no_swap = 0;
                    double side_sum = 0, back_sum = 0, side_max = 0;
                    for (int ci = 0; ci < xo.prefix_side_cycles; ++ci) {
                        const int off = (ci % 7) * 8, len = std::max(16, std::min(n_all - off, ns - (ci % 4) * 16));
                        std::vector<std::int32_t> si(prompt_ids.rbegin() + off, prompt_ids.rbegin() + off + len);
                        auto t1 = std::chrono::steady_clock::now();
                        gen.feed_cached(si.data(), len);
                        const double d1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                        auto t2 = std::chrono::steady_clock::now();
                        const std::vector<float> back = gen.feed_cached(prompt_ids.data(), n_all);
                        const double d2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
                        if (gen.prefix_stats().stash != 2 || gen.prefix_stats().restored_pos != n_all) ++no_swap;
                        if (decode_chain(back, 8) != ref_chain) {
                            ++bad;
                            if (bad <= 3) std::fprintf(stderr, "prefix side cycle %d: the decode chain differs from the first round's\n", ci);
                        }
                        side_sum += d1; back_sum += d2; side_max = std::max(side_max, d1);
                    }
                    const long rss1 = rss_mib();
                    std::fprintf(stderr, "prefix side soak: %d rounds, %d chain mismatches, %d rounds without a swap-in at %d; side request %.0f ms mean (%.0f max), swap-back %.0f ms mean; host RSS %ld -> %ld MiB (%d sequences held)\n",
                                 xo.prefix_side_cycles, bad, no_swap, n_all, side_sum / xo.prefix_side_cycles, side_max, back_sum / xo.prefix_side_cycles, rss0, rss1, gen.prefix_stats().stashed);
                    std::fprintf(stderr, "prefix side soak verdict: %s\n", (bad == 0 && no_swap == 0 && rss1 - rss0 < 512) ? "GREEN" : "RED");
                }
                gen.clear_prefix_cache();
                gen.feed_cached(prompt_ids.data(), n_pre);
                gen.feed_cached(prompt_ids.data(), n_all);
            }
            if (xo.prefix_div > 0 && xo.prefix_div < n_all - 16) {
                std::vector<std::int32_t> alt(prompt_ids.begin(), prompt_ids.end());
                for (int i = 0; i < xo.prefix_div; ++i) alt[std::size_t(n_all - xo.prefix_div + i)] = prompt_ids[std::size_t(100 + i)];
                auto t3 = std::chrono::steady_clock::now();
                const std::vector<float> via_ckpt = gen.feed_cached(alt.data(), n_all);
                const double div_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();
                const int div_rp = gen.prefix_stats().restored_pos;
                std::fprintf(stderr, "prefix diverge: last %d tokens replaced (common prefix %d) -> restored the checkpoint at %d, %.1f ms (cold prefill of all %d: %.1f ms; %.1fx)\n", xo.prefix_div, gen.prefix_stats().common,
                             div_rp, div_ms, n_all, pf_ms, pf_ms / div_ms);
                {
                    gen.reset();
                    const std::vector<float>& cold_alt = gen.feed(alt.data(), n_all);
                    std::fprintf(stderr, "prefix diverge exactness: restore at %d + prefill of the rest %s a cold prefill of the same tokens (fnv64 %016llx vs %016llx)\n", div_rp, fnv64(via_ckpt) == fnv64(cold_alt) ? "==" : "!=",
                                 static_cast<unsigned long long>(fnv64(via_ckpt)), static_cast<unsigned long long>(fnv64(cold_alt)));
                }
                gen.clear_prefix_cache();
                gen.feed_cached(prompt_ids.data(), n_all);
            }
            logits = &gen.feed_cached(prompt_ids.data(), n_all);
            if (const char* pd = std::getenv("STARLIGHT_FN_PREFIX_DECODE")) {
                const int nd = std::max(1, std::atoi(pd));
                auto chain = [&](std::vector<int>& ids, std::uint64_t& h) {
                    std::vector<float> cur = *logits;
                    h = 0;
                    for (int w = 0; w < nd; ++w) {
                        const std::int32_t t = static_cast<std::int32_t>(std::max_element(cur.begin(), cur.end()) - cur.begin());
                        ids.push_back(t);
                        cur = gen.feed(&t, 1);
                        h = h * 1099511628211ull + fnv64(cur);
                    }
                };
                std::vector<int> ids_a, ids_b;
                std::uint64_t h_a = 0, h_b = 0;
                chain(ids_a, h_a);
                logits = &gen.feed_cached(prompt_ids.data(), n_all);
                chain(ids_b, h_b);
                std::fprintf(stderr, "prefix decode-after-restore: %d tokens, chain after the restore %s the first chain (ids %s, logits hash %016llx vs %016llx)\n", nd, h_a == h_b ? "==" : "!=",
                             ids_a == ids_b ? "equal" : "DIFFER", static_cast<unsigned long long>(h_a), static_cast<unsigned long long>(h_b));
                logits = &gen.feed_cached(prompt_ids.data(), n_all);
            }
        }
        if (std::getenv("STARLIGHT_FN_REPREFILL")) {
            std::vector<float> keep = *logits;
            for (int w = 0; w < 8; ++w) {
                const std::int32_t t = gen.sample(keep, tok.domain(), [&](int id) { return tok.valid(id); }, SamplerOptions{});
                keep = gen.feed(&t, 1);
            }
            gen.reset();
            const ChunkStats ch1 = eng.chunk_stats();
            const auto t_pf1 = std::chrono::steady_clock::now();
            logits = &gen.feed(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
            const double pf1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf1).count();
            std::fprintf(stderr, "re-prefill: %zu tokens in %.0f ms (%.2f tok/s)\n", prompt_ids.size(), pf1_ms, 1000.0 * prompt_ids.size() / pf1_ms);
            std::fprintf(stderr, "re-prefill logits fnv64 %016llx\n", static_cast<unsigned long long>(fnv64(*logits)));
            report_chunks("re-prefill", ch1, eng.chunk_stats());
        }

        if (!xo.cold_only) {
        gen.reset();
        const ChunkStats ch1 = eng.chunk_stats();
        auto t_pf_warm = std::chrono::steady_clock::now();
        logits = &gen.feed(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
        const double pf_warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_warm).count();
        std::fprintf(stderr, "prefill (warm): %zu tokens in %.1f ms (%.2f tok/s)\n", prompt_ids.size(), pf_warm_ms, 1000.0 * prompt_ids.size() / pf_warm_ms);
        report_chunks("warm-prefill", ch1, eng.chunk_stats());

        gen.feed_cached(prompt_ids.data(), static_cast<int>(prompt_ids.size()));

        auto t_pf_cached = std::chrono::steady_clock::now();
        logits = &gen.feed_cached(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
        const double pf_cached_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_cached).count();
        std::fprintf(stderr, "prefill (cached prefix): %zu tokens in %.2f ms (%.2f tok/s)\n", prompt_ids.size(), pf_cached_ms, pf_cached_ms > 0 ? 1000.0 * prompt_ids.size() / pf_cached_ms : 0.0);
        }
        }

        SuffixDrafter drafter;
        for (int id : prompt_ids) drafter.append(id);
        std::vector<int> forced_ids;
        if (const char* fi = std::getenv("STARLIGHT_FN_FORCE_IDS")) {
            std::ifstream ff(fi);
            for (int v; ff >> v;) forced_ids.push_back(v);
            std::fprintf(stderr, "forced token stream: %zu ids from %s\n", forced_ids.size(), fi);
        }

        auto fs0 = eng.fetch_stats();
        auto cs0 = eng.cache_stats();
        auto tfs0 = tail ? tail->fetch_stats() : FetchStats{};
        auto tcs0 = tail ? tail->cache_stats() : CacheStats{};
        std::string out_text;
        std::vector<double> step_ms;
        int generated_count = 0;
        const StopPolicy stop_policy{xo.min_new};
        auto valid = make_valid([&](int id) { return tok.valid(id); }, tok.stop_ids(), stop_policy, generated_count);
        TokenCounts counts(eng.config().vocab);
        so.counts = &counts.v;
        std::vector<int> gen_ids;
        auto emitted = [&](int id) {
            counts.add(id);
            gen_ids.push_back(id);
        };
        const char* stopped_by = "n";
        int spec_proposed = 0, spec_accepted = 0, spec_relaxed = 0;
        const bool fast_spec = spec_k > 0 && so.temperature <= 0.f && so.presence_penalty == 0.f && eng.spec_rollback_enabled() && tok.stop_ids().size() <= 8;
        const bool sampled_spec = use_mtp && spec_k > 0 && !fast_spec && eng.spec_rollback_enabled();
        if (use_mtp && !fast_spec && !sampled_spec) {
            std::fprintf(stderr, "--drafter mtp needs the device-side rollback (--spec enables it)\n");
            return 2;
        }
        std::uint64_t spec_cycles = 0;
        std::uint64_t copy_cycles = 0, copy_proposed = 0, copy_accepted = 0;
        std::uint64_t acc_hist[9] = {};
        std::uint64_t gate_depth_hist[9] = {};
        const bool depth_trace = [] {
            const char* e = std::getenv("STARLIGHT_FN_DEPTH_TRACE");
            return e && e[0] && e[0] != '0';
        }();
        double cur_draft_ms = 0;
        auto depth_record = [&](int kk, double ms, int acc, int gen_n) {
            depth_policy.record(kk, ms, acc);
            if (depth_trace)
                std::fprintf(stderr, "DEPTH n=%d k=%d ms=%.2f dr=%.2f acc=%d | rho=%.3f a=%.2f/%.2f/%.2f best=%d\n", gen_n, kk, ms, cur_draft_ms, acc, depth_policy.rho(), depth_policy.accept(1), depth_policy.accept(2), depth_policy.accept(3), depth_policy.best());
        };
        const char* dtk_env = std::getenv("STARLIGHT_FN_DEVICE_TOPK");
        const bool device_topk = so.temperature > 0.f && so.presence_penalty == 0.f && so.top_k >= 1 && so.top_k <= k::kTopkMax && tok.stop_ids().size() <= 8 && !(dtk_env && std::string(dtk_env) == "0");
        const bool greedy_dev = false;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        const bool need_valid_dev = fast_spec || device_topk || greedy_dev || (use_loop1 && spec_k > 0);
#else
        const bool need_valid_dev = fast_spec || device_topk || greedy_dev;
#endif
        if (need_valid_dev) {
            std::vector<unsigned char> mask(static_cast<std::size_t>(eng.config().vocab), 0);
            for (int i = 0; i < std::min(tok.domain(), eng.config().vocab); ++i) mask[static_cast<std::size_t>(i)] = tok.valid(i) ? 1 : 0;
            gen.set_valid_mask(mask);
        }
        if (device_topk) gen.set_topk(so.top_k);
        const bool coupled_drafts = use_mtp && device_topk && !(std::getenv("STARLIGHT_FN_SPEC_COUPLED") && std::getenv("STARLIGHT_FN_SPEC_COUPLED")[0] == '0');
        auto stop_excl = [&]() {
            k::ArgmaxExcl e;
            if (generated_count < xo.min_new)
                for (int sid : tok.stop_ids()) e.id[e.n++] = sid;
            return e;
        };
        const bool trace_top1 = std::getenv("STARLIGHT_FN_TRACE_TOP1") != nullptr && std::getenv("STARLIGHT_FN_TRACE_TOP1")[0] == '1';
        Generator::TopK cur_topk;
        bool have_topk = false;
        bool have_pending = false;
        int pending_id = -1;

        auto emit_piece = [&](const std::string& piece, bool is_stop) {
            if (sjob) {
                if (!is_stop) sjob->push_text(piece);
            } else {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
        };
        const auto t_dec0 = std::chrono::steady_clock::now();
        while (generated_count < n_new) {
            auto t_step_start = std::chrono::steady_clock::now();
            if (sjob && sjob->cancelled.load()) {
                stopped_by = "cancelled";
                break;
            }
            const int next_id = have_pending ? pending_id
                                : (static_cast<std::size_t>(generated_count) < forced_ids.size() ? forced_ids[static_cast<std::size_t>(generated_count)]
                                                                                                   : (have_topk ? gen.sample_topk_at(cur_topk, 0, so, static_cast<std::uint64_t>(gen.position())) : gen.sample_at(*logits, tok.domain(), valid, so, static_cast<std::uint64_t>(gen.position()))));
            if (trace_top1 && !have_pending && !have_topk && next_id >= 0 && static_cast<std::size_t>(generated_count) >= forced_ids.size() && logits && static_cast<std::size_t>(next_id) < logits->size())
                std::fprintf(stderr, "TRACE %d %d %.6f\n", gen.position(), next_id, (*logits)[static_cast<std::size_t>(next_id)]);
            have_pending = false;
            have_topk = false;
            if (next_id < 0) {
                stopped_by = "no-valid-token";
                break;
            }
            const bool stop = std::find(tok.stop_ids().begin(), tok.stop_ids().end(), next_id) != tok.stop_ids().end();
            const std::string piece = tok.decode_token(next_id);
            emit_piece(piece, stop);
            if (sjob) sjob->flush();
            out_text += piece;
            drafter.append(next_id);
            ++generated_count;
            emitted(next_id);
            if (stop) stopped_by = "stop-token";
            if (stop || generated_count >= n_new) break;

            if (generated_count == measure_after) {
                fs0 = eng.fetch_stats();
                cs0 = eng.cache_stats();
                if (tail) { tfs0 = tail->fetch_stats(); tcs0 = tail->cache_stats(); }
            }

            int draft_k = 0;
            bool gated_cycle = false;
            double gate_q[8] = {};
            auto gate_row_conf = [&](const unsigned long long* keys) {
                float lg[k::kTopkMax];
                int id = 0, n = 0;
                while (n < so.top_k && n < k::kTopkMax && keys && k::topk_key_decode(keys[n], &id, &lg[n])) ++n;
                return SpecGate::nucleus_top1(lg, n, so.temperature, so.top_p);
            };
            std::int32_t draft_tokens[8];
            bool copy_cycle = false;
            int copy_match = 0;
            if (spec_k > 0 && use_mtp && copy_lmin >= 3 && depth_fixed < 0 && (fast_spec || sampled_spec)) {
                int cm = std::min({copy_kmax, k::kMaxT - 1, n_new - generated_count});
                if (generated_count < xo.min_new) cm = std::min(cm, xo.min_new - generated_count - 1);
                if (cm > 0) {
                    std::int32_t ct[8];
                    int cn = drafter.propose(cm, ct);
                    static const bool copy_sweep = std::getenv("STARLIGHT_FN_COPY_SWEEP") && std::getenv("STARLIGHT_FN_COPY_SWEEP")[0] == '1';
                    static unsigned copy_sweep_ctr = 0;
                    if (copy_sweep && cn > 1) cn = 1 + static_cast<int>(copy_sweep_ctr++ % static_cast<unsigned>(cn));
                    if (cn > 0 && drafter.last_match() >= copy_lmin) {
                        copy_cycle = true;
                        copy_match = drafter.last_match();
                        draft_k = cn;
                        for (int c = 0; c < cn; ++c) draft_tokens[c] = ct[c];
                    }
                }
            }
            if (spec_k > 0 && !copy_cycle) {
                int max_draft = std::min({spec_k, k::kMaxT - 1, n_new - generated_count});
                if (use_mtp && generated_count < xo.min_new) max_draft = std::min(max_draft, xo.min_new - generated_count - 1);
                const bool gated = use_mtp && coupled_drafts && spec_gate.enabled() && depth_fixed < 0;
                if (use_mtp && max_draft > 0 && depth_fixed >= 0) max_draft = std::min(max_draft, depth_fixed);
                else if (use_mtp && max_draft > 0 && !gated) max_draft = depth_policy.choose(max_draft);
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
                if (use_df) {
                    if (max_draft > 0) {
                        Engine::MtpSampling sp;
                        sp.valid = gen.valid_mask_dev();
                        sp.excl = stop_excl();
                        sp.K = so.top_k;
                        sp.temperature = so.temperature * draft_tau;
                        sp.top_p = so.top_p;
                        for (int c = 0; c < 8; ++c) sp.u[c] = unit_uniform(so.seed, static_cast<std::uint64_t>(gen.position() + 1 + c));
                        sp.gumbel = coupling_gumbel();
                        sp.seed = so.seed;
                        sp.index0 = static_cast<std::uint64_t>(gen.position() + 1);
                        const auto t_dr0 = std::chrono::steady_clock::now();
                        draft_k = eng.dflash_draft(next_id, gen.position(), max_draft, draft_tokens, &sp, coupled_drafts);
                        cur_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dr0).count();
                    }
                } else
#endif
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
                if (use_loop1) {
                    if (max_draft > 0) {
                        Engine::MtpSampling sp;
                        sp.valid = gen.valid_mask_dev();
                        sp.excl = stop_excl();
                        sp.K = so.top_k;
                        sp.temperature = so.temperature * draft_tau;
                        sp.top_p = so.top_p;
                        for (int c = 0; c < 8; ++c) sp.u[c] = unit_uniform(so.seed, static_cast<std::uint64_t>(gen.position() + 1 + c));
                        sp.gumbel = coupling_gumbel();
                        sp.seed = so.seed;
                        sp.index0 = static_cast<std::uint64_t>(gen.position() + 1);
                        const auto t_dr0 = std::chrono::steady_clock::now();
                        draft_k = gen.draft_loop1(next_id, max_draft, draft_tokens, coupled_drafts ? &sp : nullptr);
                        cur_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dr0).count();
                    }
                } else
#endif
                if (use_mtp_head) {
                    if (max_draft > 0) {
                        if (coupled_drafts) {
                            Engine::MtpSampling sp;
                            sp.valid = gen.valid_mask_dev();
                            sp.excl = stop_excl();
                            sp.K = so.top_k;
                            sp.temperature = so.temperature * draft_tau;
                            sp.top_p = so.top_p;
                            for (int c = 0; c < 8; ++c) sp.u[c] = unit_uniform(so.seed, static_cast<std::uint64_t>(gen.position() + 1 + c));
                            sp.gumbel = coupling_gumbel();
                            sp.seed = so.seed;
                            sp.index0 = static_cast<std::uint64_t>(gen.position() + 1);
                            eng.mtp_keys_arm(gated);
                            if (gated) {
                                sp.gate = [&](int c, const unsigned long long* keys) {
                                    gate_q[c] = gate_row_conf(keys);
                                    return spec_gate.extend(c + 1, gate_q);
                                };
                            }
                            const auto t_dr0 = std::chrono::steady_clock::now();
                            draft_k = eng.mtp_draft(next_id, max_draft, draft_tokens, &sp);
                            cur_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dr0).count();
                            gated_cycle = gated;
                        } else {
                            const auto t_dr0 = std::chrono::steady_clock::now();
                            eng.mtp_draft(next_id, max_draft, draft_tokens);
                            cur_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dr0).count();
                            draft_k = max_draft;
                        }
                    }
                } else {
                    draft_k = drafter.propose(max_draft, draft_tokens);
                    static const bool oracle_draft = [] { const char* e = std::getenv("STARLIGHT_FN_ORACLE_DRAFT"); return e && e[0] && e[0] != '0'; }();
                    if (oracle_draft && !forced_ids.empty()) {
                        draft_k = 0;
                        for (; draft_k < max_draft && static_cast<std::size_t>(generated_count + draft_k) < forced_ids.size(); ++draft_k) draft_tokens[draft_k] = forced_ids[static_cast<std::size_t>(generated_count + draft_k)];
                        static const bool oracle_bad = [] { const char* e = std::getenv("STARLIGHT_FN_ORACLE_BAD"); return e && e[0] && e[0] != '0'; }();
                        if (oracle_bad && draft_k > 0) {
                            static unsigned bad_win = 0;
                            const int j = static_cast<int>(bad_win++ % static_cast<unsigned>(draft_k + 1));
                            if (j < draft_k) draft_tokens[j] ^= 1;
                        }
                    }
                }
            }

            if (draft_k <= 0) {
                const std::int32_t t = next_id;
                if (device_topk) {
                    cur_topk = gen.feed_topk(&t, 1, stop_excl());
                    have_topk = true;
                } else {
                    logits = &gen.feed(&t, 1);
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step_start).count();
                if (use_mtp) depth_record(0, ms, 0, generated_count);
                if (generated_count >= measure_after) step_ms.push_back(ms);
            } else if (fast_spec && (generated_count >= xo.min_new || generated_count + draft_k < xo.min_new)) {
                spec_proposed += draft_k;
                std::int32_t win_tokens[9];
                win_tokens[0] = next_id;
                for (int d = 0; d < draft_k; ++d) win_tokens[d + 1] = draft_tokens[d];
                const int win_T = 1 + draft_k;
                k::ArgmaxExcl excl;
                if (generated_count < xo.min_new)
                    for (int sid : tok.stop_ids()) excl.id[excl.n++] = sid;
                const int win_pos0 = gen.position();
                const std::int32_t* y = gen.feed_window_argmax(win_tokens, win_T, excl);
                int accepted = 0;
                bool halt = false;
                for (int d = 0; d < draft_k; ++d) {
                    if (y[d] != draft_tokens[d]) break;
                    const int did = draft_tokens[d];
                    const bool dstop = std::find(tok.stop_ids().begin(), tok.stop_ids().end(), did) != tok.stop_ids().end();
                    const std::string dpiece = tok.decode_token(did);
                    emit_piece(dpiece, dstop);
                    out_text += dpiece;
                    drafter.append(did);
                    ++generated_count;
                    emitted(did);
                    ++accepted;
                    if (dstop) halt = true;
                    if (dstop || generated_count >= n_new) break;
                }
                if (trace_top1)
                    for (int d = 0; d <= accepted; ++d) std::fprintf(stderr, "TRACE %d %d %.6f\n", win_pos0 + d + 1, y[d], gen.window_top1()[d]);
                spec_accepted += accepted;
                ++spec_cycles;
                ++acc_hist[accepted];
                if (copy_cycle) { ++copy_cycles; copy_proposed += static_cast<std::uint64_t>(draft_k); copy_accepted += static_cast<std::uint64_t>(accepted); }
                gen.spec_commit(accepted);
                have_pending = true;
                pending_id = y[accepted];
                if (halt) {
                    stopped_by = "stop-token";
                    break;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step_start).count();
                const int tokens_produced = 1 + accepted;
                static const bool win_trace = [] { const char* e = std::getenv("STARLIGHT_FN_WIN_TRACE"); return e && e[0] && e[0] != '0'; }();
                if (win_trace) std::fprintf(stderr, "WIN n=%d T=%d acc=%d ms=%.2f\n", generated_count, win_T, accepted, ms);
                if (use_mtp && !copy_cycle) depth_record(draft_k, ms, accepted, generated_count);
                else if (copy_cycle && depth_trace) std::fprintf(stderr, "COPY n=%d rows=%d L=%d ms=%.2f acc=%d\n", generated_count, draft_k, copy_match, ms, accepted);
                if (generated_count >= measure_after)
                    for (int tp = 0; tp < tokens_produced; ++tp) step_ms.push_back(ms / double(tokens_produced));
            } else if (sampled_spec) {
                spec_proposed += draft_k;
                std::int32_t win_tokens[9];
                win_tokens[0] = next_id;
                for (int d = 0; d < draft_k; ++d) win_tokens[d + 1] = draft_tokens[d];
                const int win_T = 1 + draft_k;
                const float* win_lg = nullptr;
                const Generator::TopK* win_topk = nullptr;
                const int win_pos0 = gen.position();
                if (device_topk) win_topk = &gen.feed_window_topk(win_tokens, win_T, stop_excl());
                else win_lg = gen.feed_window_logits(win_tokens, win_T);
                const int V = eng.config().vocab;
                int accepted = 0, bonus = -1;
                bool halt = false;
                if (win_topk) {
                    static std::FILE* dump_f = nullptr;
                    static bool dump_tried = false;
                    static std::uint32_t dump_win = 0;
                    if (!dump_tried) {
                        dump_tried = true;
                        if (const char* dp = std::getenv("STARLIGHT_FN_SPEC_DUMP"); dp && dp[0]) {
                            dump_f = std::fopen(dp, "wb");
                            if (!dump_f) throw std::runtime_error(std::string("cannot open STARLIGHT_FN_SPEC_DUMP file ") + dp);
                        }
                    }
                    if (dump_f) {
                        ++dump_win;
                        int smp[9];
                        int first_miss = draft_k;
                        for (int d = 0; d <= draft_k; ++d) {
                            smp[d] = gen.sample_topk_at(*win_topk, d, so, static_cast<std::uint64_t>(win_pos0 + d + 1));
                            if (d < draft_k && first_miss == draft_k && smp[d] != draft_tokens[d]) first_miss = d;
                        }
                        for (int d = 0; d < draft_k; ++d) {
                            const unsigned long long* qk = eng.mtp_dump_keys(d);
                            int qid[k::kTopkMax];
                            float ql[k::kTopkMax];
                            int nq = 0;
                            if (qk)
                                while (nq < so.top_k && nq < k::kTopkMax && k::topk_key_decode(qk[nq], &qid[nq], &ql[nq])) ++nq;
                            const std::int32_t hdr[11] = {0x31445053, static_cast<std::int32_t>(dump_win), d, draft_k, d <= first_miss ? 1 : 0, draft_tokens[d], smp[d], win_topk->n[d], nq,
                                                          win_pos0 + d + 1, so.top_k};
                            const std::uint64_t sd = so.seed;
                            const float tp[2] = {so.temperature, so.top_p};
                            std::fwrite(hdr, sizeof hdr, 1, dump_f);
                            std::fwrite(&sd, sizeof sd, 1, dump_f);
                            std::fwrite(tp, sizeof tp, 1, dump_f);
                            std::fwrite(win_topk->id[d], sizeof(int), static_cast<std::size_t>(win_topk->n[d]), dump_f);
                            std::fwrite(win_topk->logit[d], sizeof(float), static_cast<std::size_t>(win_topk->n[d]), dump_f);
                            std::fwrite(qid, sizeof(int), static_cast<std::size_t>(nq), dump_f);
                            std::fwrite(ql, sizeof(float), static_cast<std::size_t>(nq), dump_f);
                        }
                        std::fflush(dump_f);
                    }
                }
                std::vector<float> lg_at(device_topk ? 0 : static_cast<std::size_t>(V));
                for (int d = 0; d <= draft_k; ++d) {
                    int sampled_id;
                    bool kept_relaxed = false;
                    if (win_topk) {
                        if (spec_keep_p > 0.0 && !copy_cycle && d < draft_k) {
                            const RowVerdict rv = verify_row(win_topk->id[d], win_topk->logit[d], win_topk->n[d], so, so.seed, static_cast<std::uint64_t>(win_pos0 + d + 1), draft_tokens[d], spec_keep_p);
                            sampled_id = rv.emit;
                            kept_relaxed = rv.relaxed;
                        } else
                            sampled_id = gen.sample_topk_at(*win_topk, d, so, static_cast<std::uint64_t>(win_pos0 + d + 1));
                    } else {
                        std::memcpy(lg_at.data(), win_lg + std::size_t(d) * V, std::size_t(V) * sizeof(float));
                        sampled_id = gen.sample_at(lg_at, tok.domain(), valid, so, static_cast<std::uint64_t>(win_pos0 + d + 1));
                    }
                    if (d < draft_k && sampled_id == draft_tokens[d]) {
                        const bool dstop = std::find(tok.stop_ids().begin(), tok.stop_ids().end(), sampled_id) != tok.stop_ids().end();
                        const std::string dpiece = tok.decode_token(sampled_id);
                        emit_piece(dpiece, dstop);
                        out_text += dpiece;
                        drafter.append(sampled_id);
                        ++generated_count;
                        emitted(sampled_id);
                        ++accepted;
                        if (kept_relaxed) ++spec_relaxed;
                        if (dstop) halt = true;
                        if (dstop || generated_count >= n_new) break;
                    } else {
                        bonus = sampled_id;
                        break;
                    }
                }
                spec_accepted += accepted;
                ++spec_cycles;
                ++acc_hist[accepted];
                if (copy_cycle) { ++copy_cycles; copy_proposed += static_cast<std::uint64_t>(draft_k); copy_accepted += static_cast<std::uint64_t>(accepted); }
                gen.spec_commit(accepted);
                have_pending = bonus >= 0;
                pending_id = bonus;
                if (halt) {
                    stopped_by = "stop-token";
                    break;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step_start).count();
                const int tokens_produced = 1 + accepted;
                if (gated_cycle) {
                    for (int d = 0; d < draft_k; ++d) gate_q[d] = gate_row_conf(eng.mtp_dump_keys(d));
                    spec_gate.observe(draft_k, gate_q, accepted);
                    spec_gate.cycle(draft_k, ms, tokens_produced);
                    ++gate_depth_hist[draft_k];
                    if (depth_trace)
                        std::fprintf(stderr, "GATE n=%d k=%d ms=%.2f dr=%.2f acc=%d q=%.3f/%.3f/%.3f lam=%.4f c=%.1f/%.1f/%.1f\n", generated_count, draft_k, ms, cur_draft_ms, accepted, gate_q[0], gate_q[1], gate_q[2], spec_gate.lambda(),
                                     spec_gate.cost(1), spec_gate.cost(2), spec_gate.cost(3));
                }
                if (use_mtp && !copy_cycle) depth_record(draft_k, ms, accepted, generated_count);
                else if (copy_cycle && depth_trace) std::fprintf(stderr, "COPY n=%d rows=%d L=%d ms=%.2f acc=%d\n", generated_count, draft_k, copy_match, ms, accepted);
                if (generated_count >= measure_after)
                    for (int tp = 0; tp < tokens_produced; ++tp) step_ms.push_back(ms / double(tokens_produced));
            } else {
                spec_proposed += draft_k;
                Generator::State saved = gen.save_state();

                std::int32_t win_tokens[9];
                win_tokens[0] = next_id;
                for (int d = 0; d < draft_k; ++d) win_tokens[d + 1] = draft_tokens[d];
                const int win_T = 1 + draft_k;

                const float* win_lg = gen.feed_window(win_tokens, win_T);
                const int V = eng.config().vocab;

                int accepted = 0;
                for (int d = 0; d < draft_k; ++d) {
                    std::vector<float> lg_at(win_lg + std::size_t(d) * V, win_lg + std::size_t(d + 1) * V);
                    const int sampled_id = gen.sample(lg_at, tok.domain(), valid, so);
                    if (sampled_id == draft_tokens[d]) {
                        const bool dstop = std::find(tok.stop_ids().begin(), tok.stop_ids().end(), sampled_id) != tok.stop_ids().end();
                        const std::string dpiece = tok.decode_token(sampled_id);
                        emit_piece(dpiece, dstop);
                        out_text += dpiece;
                        drafter.append(sampled_id);
                        ++generated_count;
                        emitted(sampled_id);
                        ++accepted;
                        if (dstop || generated_count >= n_new) break;
                    } else {
                        break;
                    }
                }

                spec_accepted += accepted;

                if (accepted == draft_k) {
                    logits = &gen.last_logits();
                } else {
                    gen.restore_state(saved);
                    std::vector<std::int32_t> commit_tokens;
                    commit_tokens.push_back(next_id);
                    for (int a = 0; a < accepted; ++a) commit_tokens.push_back(draft_tokens[a]);
                    logits = &gen.feed(commit_tokens.data(), static_cast<int>(commit_tokens.size()));
                }

                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step_start).count();
                const int tokens_produced = 1 + accepted;
                if (generated_count >= measure_after) {
                    for (int tp = 0; tp < tokens_produced; ++tp) {
                        step_ms.push_back(ms / double(tokens_produced));
                    }
                }
            }
        }
        if (const char* tl = std::getenv("STARLIGHT_FN_TOKEN_LOG"); tl && tl[0]) {
            if (FILE* lf = std::fopen(tl, "a")) {
                std::fprintf(lf, "{\"p\":[");
                for (std::size_t i = 0; i < prompt_ids.size(); ++i) std::fprintf(lf, i ? ",%d" : "%d", static_cast<int>(prompt_ids[i]));
                std::fprintf(lf, "],\"g\":[");
                for (std::size_t i = 0; i < gen_ids.size(); ++i) std::fprintf(lf, i ? ",%d" : "%d", static_cast<int>(gen_ids[i]));
                std::fprintf(lf, "]}\n");
                std::fclose(lf);
            }
        }
        if (sjob) {
            serve::Usage u;
            u.prompt_tokens = static_cast<int>(prompt_ids.size());
            u.completion_tokens = generated_count;
            u.cached_tokens = cached_tokens;
            u.prefill_ms = pf_ms;
            u.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
            u.spec_proposed = spec_proposed;
            u.spec_accepted = spec_accepted;
            u.finish = std::string(stopped_by) == "stop-token" ? "stop" : std::string(stopped_by) == "cancelled" ? "cancelled" : "length";
            sjob->finish(u);
            std::fprintf(stderr, "serve: reply %d tokens in %.1f ms (%.2f tok/s), finish %s\n", generated_count, u.decode_ms, u.decode_ms > 0 ? 1000.0 * std::max(0, generated_count - 1) / u.decode_ms : 0.0, u.finish.c_str());
            host_watch.note("whole request", hs0);
        } else {
            std::printf("\n");
        }
        if (spec_proposed > 0) {
            std::fprintf(stderr, "speculative decoding: proposed %d, accepted %d (acceptance rate %.1f%%)\n",
                         spec_proposed, spec_accepted, 100.0 * double(spec_accepted) / double(spec_proposed));
            if (spec_keep_p > 0.0)
                std::fprintf(stderr, "relaxed acceptance (keep-p %g): %d of the %d accepted guesses were not the full model's own draw (%.1f%% of the proposed)\n",
                             spec_keep_p, spec_relaxed, spec_accepted, 100.0 * double(spec_relaxed) / double(spec_proposed));
        }
        if (spec_cycles > 0) {
            std::fprintf(stderr, "spec cycles: %llu, tokens/cycle %.3f; accepted-per-cycle histogram:", static_cast<unsigned long long>(spec_cycles), 1.0 + double(spec_accepted) / double(spec_cycles));
            for (int i = 0; i <= std::min(spec_k, 8); ++i) std::fprintf(stderr, " %d:%llu", i, static_cast<unsigned long long>(acc_hist[i]));
            std::fprintf(stderr, "\n");
        }
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
        if (use_df) std::fprintf(stderr, "%s\n", eng.dflash_report().c_str());
#endif
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (eng.loop_adapter_active() || eng.loop_passes() > 1) {
            std::fprintf(stderr, "%s\n", eng.loop_stats_line().c_str());
        }
#endif
        if (use_mtp) {
            std::fprintf(stderr, "spec depth (%s):", (adapt_env && adapt_env[0] == '0') ? "fixed" : "adaptive");
            for (int d = 0; d <= depth_policy.kmax(); ++d)
                if (depth_policy.pulls(d) > 0) std::fprintf(stderr, " k=%d %.1f ms/cycle (%ld cycles)", d, depth_policy.cycle_ms(d), depth_policy.pulls(d));
            std::fprintf(stderr, "; rho %.2f, acceptance a1..:", depth_policy.rho());
            for (int d = 1; d <= depth_policy.kmax(); ++d) std::fprintf(stderr, " %.2f", depth_policy.accept(d));
            std::fprintf(stderr, "\n");
            if (copy_lmin >= 3 && use_mtp)
                std::fprintf(stderr, "copy drafter (F2, Lmin %d, K %d): %llu of %llu windows drafted by copying, %llu rows proposed, %llu accepted (%.1f %%), %.2f tokens per copy window\n", copy_lmin, copy_kmax,
                             static_cast<unsigned long long>(copy_cycles), static_cast<unsigned long long>(spec_cycles), static_cast<unsigned long long>(copy_proposed), static_cast<unsigned long long>(copy_accepted),
                             copy_proposed ? 100.0 * double(copy_accepted) / double(copy_proposed) : 0.0, copy_cycles ? 1.0 + double(copy_accepted) / double(copy_cycles) : 0.0);
            if (spec_gate.enabled()) {
                std::fprintf(stderr, "spec gate (A2): cycles by rows drafted:");
                for (int d = 1; d <= spec_gate.kmax(); ++d) std::fprintf(stderr, " %d:%llu", d, static_cast<unsigned long long>(gate_depth_hist[d]));
                std::fprintf(stderr, "; lambda %.4f tokens/ms, cycle ms by rows:", spec_gate.lambda());
                for (int d = 1; d <= spec_gate.kmax(); ++d) std::fprintf(stderr, " %.1f", spec_gate.cost(d));
                std::fprintf(stderr, "\n");
            }
            if (use_mtp_head) {
                eng.mtp_route_report();
                static Engine::MtpStats mtp_prev;
                const auto ms = eng.mtp_stats();
                std::fprintf(stderr, "mtp: %llu draft-chain steps, %llu history rows, %.1f ms in the head (%.2f ms per cycle; lifetime %llu steps, %llu rows, %.1f ms)\n", static_cast<unsigned long long>(ms.steps - mtp_prev.steps),
                             static_cast<unsigned long long>(ms.history - mtp_prev.history), ms.ms - mtp_prev.ms, spec_cycles ? (ms.ms - mtp_prev.ms) / double(spec_cycles) : 0.0, static_cast<unsigned long long>(ms.steps),
                             static_cast<unsigned long long>(ms.history), ms.ms);
                mtp_prev = ms;
            }
        }
        if (!step_ms.empty()) {
            std::vector<double> s = step_ms;
            std::sort(s.begin(), s.end());
            double sum = 0;
            for (double v : step_ms) sum += v;
            std::fprintf(stderr, "decode: %zu steps, mean %.1f ms (%.2f tok/s), median %.1f ms, min %.1f ms, max %.1f ms\n", step_ms.size(), sum / step_ms.size(), 1000.0 * step_ms.size() / sum, s[s.size() / 2], s.front(), s.back());
            {
                const auto q = [&](double f) { return s[std::min(s.size() - 1, static_cast<std::size_t>(f * double(s.size())))]; };
                double tsum = 0;
                std::size_t tn = 0;
                for (double v : step_ms)
                    if (v <= 3.0 * s[s.size() / 2]) { tsum += v; ++tn; }
                std::fprintf(stderr, "decode quartiles: p10 %.1f p25 %.1f p50 %.1f p75 %.1f p90 %.1f p99 %.1f ms; trimmed mean %.2f ms over %zu of %zu steps (%.2f tok/s)\n", q(0.10), q(0.25), q(0.50), q(0.75), q(0.90), q(0.99),
                             tn ? tsum / double(tn) : 0.0, tn, step_ms.size(), tn ? 1000.0 * double(tn) / tsum : 0.0);
                const std::size_t W = std::max<std::size_t>(20, step_ms.size() / 8);
                std::fprintf(stderr, "decode windows of %zu tokens (tok/s):", W);
                for (std::size_t i = 0; i + W <= step_ms.size(); i += W) {
                    double ws = 0;
                    for (std::size_t j = i; j < i + W; ++j) ws += step_ms[j];
                    std::fprintf(stderr, " %.1f", 1000.0 * double(W) / ws);
                }
                std::fprintf(stderr, "\n");
            }
            {
                const auto fs = eng.fetch_stats();
                const auto cs = eng.cache_stats();
                const double nt = double(step_ms.size());
                const double dh = double(cs.hits - cs0.hits), dm = double(cs.misses - cs0.misses + cs.overflow - cs0.overflow);
                std::fprintf(stderr, "decode-only: cache hit rate %.1f%% (%.1f hits + %.1f misses per token), %.1f MB/token over the link\n", 100.0 * dh / std::max(1.0, dh + dm), dh / nt, dm / nt,
                             double(fs.bytes_fetched - fs0.bytes_fetched) / 1e6 / nt);
                std::fprintf(stderr, "decode-only prefetch: %.1f experts/token filled speculatively, %.1f used (precision %.1f%%), %.1f wasted evictions/token; demand misses %.1f/token\n", double(cs.spec_filled - cs0.spec_filled) / nt,
                             double(cs.spec_used - cs0.spec_used) / nt, 100.0 * double(cs.spec_used - cs0.spec_used) / std::max(1.0, double(cs.spec_filled - cs0.spec_filled)),
                             double(cs.spec_wasted - cs0.spec_wasted) / nt, double(cs.misses - cs0.misses) / nt);
                std::fprintf(stderr, "decode-only link: %.1f MB/token = demand %.1f + speculative %.1f\n", double(fs.bytes_fetched - fs0.bytes_fetched) / 1e6 / nt + double(cs.spec_bytes - cs0.spec_bytes) / 1e6 / nt,
                             double(fs.bytes_fetched - fs0.bytes_fetched) / 1e6 / nt, double(cs.spec_bytes - cs0.spec_bytes) / 1e6 / nt);
                {
                    std::fprintf(stderr, "decode-only prefetch by predicted rank (fills/token, precision):");
                    for (int r = 0; r < 16; ++r) {
                        const double f = double(cs.rank_filled[r] - cs0.rank_filled[r]);
                        if (f > 0) std::fprintf(stderr, " r%d %.1f %.0f%%", r, f / nt, 100.0 * double(cs.rank_used[r] - cs0.rank_used[r]) / f);
                    }
                    std::fprintf(stderr, "\n");
                }
                {
                    bool any = false;
                    for (int q = 0; q < 8; ++q) any = any || cs.conf_filled[q] > cs0.conf_filled[q];
                    if (any) {
                        std::fprintf(stderr, "decode-only prefetch by probability octave (fills/token, precision; q0 p>1/4, q1 >1/8, q2 >1/16, q3 >1/32, q4 >1/64, q5 >1/128, q6 >1/256):");
                        for (int q = 0; q < 8; ++q) {
                            const double f = double(cs.conf_filled[q] - cs0.conf_filled[q]);
                            if (f > 0) std::fprintf(stderr, " q%d %.1f %.0f%%", q, f / nt, 100.0 * double(cs.conf_used[q] - cs0.conf_used[q]) / f);
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
                if (cs.arena_slots)
                    std::fprintf(stderr, "decode-only host arena (%llu of %llu slots grown): demand %.1f hits + %.1f stages per token, prefetch %.1f hits + %.1f stages + %.1f pageable per token\n",
                                 static_cast<unsigned long long>(cs.arena_allocated), static_cast<unsigned long long>(cs.arena_slots), double(cs.arena_demand_hits - cs0.arena_demand_hits) / nt,
                                 double(cs.arena_demand_stages - cs0.arena_demand_stages) / nt, double(cs.arena_pf_hits - cs0.arena_pf_hits) / nt, double(cs.arena_pf_stages - cs0.arena_pf_stages) / nt,
                                 double(cs.arena_pf_pageable - cs0.arena_pf_pageable) / nt);
                if (cs.arena_warm_staged > cs0.arena_warm_staged)
                    std::fprintf(stderr, "decode-only arena-only (warm) stages: %.1f/token, %.1f used (precision %.1f%%), %.1f evicted unused/token\n", double(cs.arena_warm_staged - cs0.arena_warm_staged) / nt,
                                 double(cs.arena_warm_used - cs0.arena_warm_used) / nt, 100.0 * double(cs.arena_warm_used - cs0.arena_warm_used) / std::max(1.0, double(cs.arena_warm_staged - cs0.arena_warm_staged)),
                                 double(cs.arena_warm_wasted - cs0.arena_warm_wasted) / nt);
                std::fprintf(stderr, "decode-only host ms/token inside moe(): router-issue %.2f, sync(device backlog) %.2f, miss-copy issue %.2f, expert-kernel issue %.2f\n", (fs.router_issue_ms - fs0.router_issue_ms) / nt,
                             (fs.sync_ms - fs0.sync_ms) / nt, (fs.fetch_issue_ms - fs0.fetch_issue_ms) / nt, (fs.expert_issue_ms - fs0.expert_issue_ms) / nt);
                if (tail) {
                    const auto tfs = tail->fetch_stats();
                    const auto tcs = tail->cache_stats();
                    const double th = double(tcs.hits - tcs0.hits), tm = double(tcs.misses - tcs0.misses + tcs.overflow - tcs0.overflow);
                    const double tmb = double(tfs.bytes_fetched - tfs0.bytes_fetched) / 1e6 / nt, fmb = double(fs.bytes_fetched - fs0.bytes_fetched) / 1e6 / nt;
                    std::fprintf(stderr, "decode-only tail stage: cache hit rate %.1f%% (%.1f hits + %.1f misses per token), %.1f MB/token over the link, host ms/token inside moe(): sync(device backlog) %.2f\n", 100.0 * th / std::max(1.0, th + tm), th / nt, tm / nt, tmb,
                                 (tfs.sync_ms - tfs0.sync_ms) / nt);
                    std::fprintf(stderr, "decode-only tail stage prefetch: %.1f experts/token filled speculatively, %.1f used (precision %.1f%%), %.1f wasted evictions/token; demand misses %.1f/token\n", double(tcs.spec_filled - tcs0.spec_filled) / nt,
                                 double(tcs.spec_used - tcs0.spec_used) / nt, 100.0 * double(tcs.spec_used - tcs0.spec_used) / std::max(1.0, double(tcs.spec_filled - tcs0.spec_filled)), double(tcs.spec_wasted - tcs0.spec_wasted) / nt,
                                 double(tcs.misses - tcs0.misses) / nt);
                    const double fh = dh, fm = dm;
                    std::fprintf(stderr, "decode-only both stages: cache hit rate %.1f%% (%.1f hits + %.1f misses per token), %.1f MB/token over the links (front %.1f + tail %.1f)\n", 100.0 * (fh + th) / std::max(1.0, fh + th + fm + tm), (fh + th) / nt, (fm + tm) / nt,
                                 fmb + tmb, fmb, tmb);
                }
            }
            if (eng.cache_stats().slots) {
                const auto c = eng.cache_stats();
                std::fprintf(stderr, "expert cache: %llu slots, hits %llu, misses %llu, overflow %llu (hit rate %.1f%% over prefill + decode)\n", static_cast<unsigned long long>(c.slots), static_cast<unsigned long long>(c.hits),
                             static_cast<unsigned long long>(c.misses), static_cast<unsigned long long>(c.overflow), 100.0 * double(c.hits) / double(std::max<std::uint64_t>(1, c.hits + c.misses + c.overflow)));
            }
            std::fprintf(stderr, "expert fetch: %llu layer calls, %llu experts, %.1f MB (%.1f MB/token)\n", static_cast<unsigned long long>(eng.fetch_stats().layer_calls), static_cast<unsigned long long>(eng.fetch_stats().experts_fetched), static_cast<double>(eng.fetch_stats().bytes_fetched) / 1e6, static_cast<double>(eng.fetch_stats().bytes_fetched) / 1e6 / (step_ms.size() + 1));
            if (tail) {
                const auto tc = tail->cache_stats();
                if (tc.slots)
                    std::fprintf(stderr, "tail stage expert cache: %llu slots, hits %llu, misses %llu, overflow %llu (hit rate %.1f%% over prefill + decode)\n", static_cast<unsigned long long>(tc.slots), static_cast<unsigned long long>(tc.hits),
                                 static_cast<unsigned long long>(tc.misses), static_cast<unsigned long long>(tc.overflow), 100.0 * double(tc.hits) / double(std::max<std::uint64_t>(1, tc.hits + tc.misses + tc.overflow)));
                std::fprintf(stderr, "tail stage expert fetch: %llu layer calls, %llu experts, %.1f MB\n", static_cast<unsigned long long>(tail->fetch_stats().layer_calls), static_cast<unsigned long long>(tail->fetch_stats().experts_fetched),
                             static_cast<double>(tail->fetch_stats().bytes_fetched) / 1e6);
            }
        }
        eng.car_audit_report();
        if (const std::string cmz = eng.cpu_miss_line(); !cmz.empty()) std::fprintf(stderr, "%s\n", cmz.c_str());
        eng.tp_route_report();
        if (const std::string pc = eng.prefill_chain_line(); !pc.empty()) std::fprintf(stderr, "%s\n", pc.c_str());
        if (const std::string pl = eng.pp_stats_line(); !pl.empty()) std::fprintf(stderr, "%s\n", pl.c_str());
        if (const std::string cl = eng.logits_chain_line(); !cl.empty()) std::fprintf(stderr, "%s\n", cl.c_str());
        {
            std::fprintf(stderr, "%s\n", summary_sampling(so).c_str());
            std::fprintf(stderr, "%s\n", summary_stop(stop_policy, n_new, generated_count, stopped_by).c_str());
            std::fprintf(stderr, "summary prompt tokens=%zu source=%s\n", prompt_ids.size(), !xo.prompt_file.empty() ? "file" : !ids_arg.empty() ? "ids" : !chat.empty() ? "chat" : "text");
            std::fprintf(stderr, "summary prefill_cold ms=%.1f tok_s=%.2f\n", pf_ms, pf_ms > 0 ? 1000.0 * double(prompt_ids.size()) / pf_ms : 0.0);
            if (!step_ms.empty()) {
                std::vector<double> sd = step_ms;
                std::sort(sd.begin(), sd.end());
                double sum_ms = 0, trimmed_sum = 0;
                std::size_t trimmed_n = 0;
                for (double v : step_ms) {
                    sum_ms += v;
                    if (v <= 3.0 * sd[sd.size() / 2]) {
                        trimmed_sum += v;
                        ++trimmed_n;
                    }
                }
                std::fprintf(stderr, "summary decode steps=%zu mean_ms=%.3f tok_s=%.3f median_ms=%.3f trimmed_steps=%zu trimmed_tok_s=%.3f\n", step_ms.size(), sum_ms / double(step_ms.size()),
                             1000.0 * double(step_ms.size()) / sum_ms, sd[sd.size() / 2], trimmed_n, trimmed_n ? 1000.0 * double(trimmed_n) / trimmed_sum : 0.0);
            } else {
                std::fprintf(stderr, "summary decode steps=0\n");
            }
            std::fprintf(stderr, "summary config max_ctx=%d spec=%d prefetch=%d prefill_chunk=%d prefill_loan=%d chunk_ring=%d reserve_mib=%d cache_gib=%g host_arena_gib=%g host_arena_pool_mib=%g measure_after=%d cold_only=%d expert_slots=%llu device=%d\n",
                         max_ctx, spec_k, prefetch ? 1 : 0, prefill_chunk, prefill_loan, chunk_ring, reserve_mib, cache_gib, host_arena_gib, host_arena_pool_mib, measure_after, xo.cold_only ? 1 : 0,
                         static_cast<unsigned long long>(eng.cache_stats().slots), dev_id);
            if (xo.print_token_ids) std::fprintf(stderr, "%s\n", summary_ids(gen_ids).c_str());
            std::fprintf(stderr, "summary end\n");
        }
        if (!sjob) return 0;
        } catch (const PrefillCancelled& pc) {
            if (!sjob) throw;
            std::fprintf(stderr, "serve: request cancelled during its prefill at position %d of %zu tokens (the prefix cache keeps %d)\n", pc.pos, ids.size(), gen.prefix_stats().kept);
            host_watch.note("cancelled", hs0);
            serve::Usage u;
            u.finish = "cancelled";
            u.prompt_tokens = static_cast<int>(ids.size());
            u.cached_tokens = std::max(0, gen.prefix_stats().restored_pos);
            sjob->finish(u);
        } catch (const std::exception& e) {
            if (!sjob) throw;
            std::fprintf(stderr, "serve: request failed: %s\n", e.what());
            host_watch.note("failed", hs0, true);
            sjob->fail(500, e.what());
            gen.reset();
            gen.clear_prefix_cache();
        }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
