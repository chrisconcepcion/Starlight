#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

namespace starlight::runtime::tp2 {

class VocabOutputCounter {
public:
    static constexpr std::uint64_t kFlushEveryTokens = 100000;
    static constexpr std::uint64_t kLogEveryTokens = 10000;

    VocabOutputCounter() = default;
    VocabOutputCounter(const VocabOutputCounter&) = delete;
    VocabOutputCounter& operator=(const VocabOutputCounter&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] std::uint64_t total() const noexcept { return total_; }

    void init(int vocab_size, const std::vector<int>* draft_vocab, std::string out_dir,
              std::uint64_t flush_every = kFlushEveryTokens,
              std::uint64_t log_every = kLogEveryTokens) {
        if (enabled_ || out_dir.empty()) { return; }
        enabled_ = true;
        vocab_size_ = vocab_size;
        out_dir_ = std::move(out_dir);
        flush_every_ = flush_every;
        log_every_ = log_every;
        counts_.assign(static_cast<std::size_t>(vocab_size), 0);
        if (draft_vocab != nullptr) {
            in_vocab_.assign(static_cast<std::size_t>(vocab_size), false);
            for (int id : *draft_vocab) {
                if (id >= 0 && id < vocab_size) { in_vocab_[static_cast<std::size_t>(id)] = true; }
            }
        }
    }

    void add(const int* ids, int n) {
        if (!enabled_ || n <= 0) { return; }
        for (int j = 0; j < n; ++j) {
            const int id = ids[j];
            if (id < 0 || id >= vocab_size_) { continue; }
            ++counts_[static_cast<std::size_t>(id)];
            ++total_;
            if (!in_vocab_.empty() && in_vocab_[static_cast<std::size_t>(id)]) { ++in_vocab_total_; }
        }
        if (log_every_ > 0 && total_ - last_log_ >= log_every_) {
            last_log_ = total_;
            std::printf("[vocab] coverage=%.3f%% accepted_tokens=%llu\n", coverage_pct(),
                        static_cast<unsigned long long>(total_));
        }
        if (total_ - last_flush_ >= flush_every_) {
            last_flush_ = total_;
            flush("periodic");
        }
    }

    [[nodiscard]] double coverage_pct() const noexcept {
        if (in_vocab_.empty() || total_ == 0) { return -1.0; }
        return 100.0 * static_cast<double>(in_vocab_total_) / static_cast<double>(total_);
    }

    std::string flush(const char* reason) {
        if (!enabled_) { return {}; }
        const std::uint64_t delta = total_ - flushed_total_;
        if (delta == 0) { return {}; }
        char ts[32];
        std::time_t now = std::time(nullptr);
        std::tm tm_utc{};
#if defined(_WIN32)
        gmtime_s(&tm_utc, &now);
#else
        gmtime_r(&now, &tm_utc);
#endif
        std::snprintf(ts, sizeof(ts), "%04d%02d%02d_%02d%02d%02d", tm_utc.tm_year + 1900,
                      tm_utc.tm_mon + 1, tm_utc.tm_mday, tm_utc.tm_hour, tm_utc.tm_min,
                      tm_utc.tm_sec);
        const std::string path = out_dir_ + "/output_counts_" + ts +
                                 "_" + std::to_string(++flush_seq_) + ".bin";
        std::ofstream f(path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "[vocab] flush: cannot open %s\n", path.c_str());
            return {};
        }
        const char magic[8] = {'N', 'I', 'N', 'F', 'C', 'O', 'U', 'T'};
        const std::uint32_t version = 1;
        const std::uint32_t vsz = static_cast<std::uint32_t>(vocab_size_);
        f.write(magic, 8);
        f.write(reinterpret_cast<const char*>(&version), sizeof(version));
        f.write(reinterpret_cast<const char*>(&vsz), sizeof(vsz));
        f.write(reinterpret_cast<const char*>(&delta), sizeof(delta));
        f.write(reinterpret_cast<const char*>(counts_.data()),
                static_cast<std::streamsize>(counts_.size() * sizeof(std::uint32_t)));
        f.close();
        std::fill(counts_.begin(), counts_.end(), 0);
        flushed_total_ += delta;
        std::printf("[vocab] flush(%s) +%llu accepted tokens -> %s coverage=%.3f%%\n", reason,
                    static_cast<unsigned long long>(delta), path.c_str(), coverage_pct());
        return path;
    }

private:
    bool enabled_ = false;
    int vocab_size_ = 0;
    std::string out_dir_;
    std::uint64_t flush_every_ = kFlushEveryTokens;
    std::uint64_t log_every_ = kLogEveryTokens;
    std::vector<std::uint32_t> counts_;
    std::vector<bool> in_vocab_;
    std::uint64_t total_ = 0;
    std::uint64_t in_vocab_total_ = 0;
    std::uint64_t last_flush_ = 0;
    std::uint64_t flushed_total_ = 0;
    std::uint64_t last_log_ = 0;
    std::uint32_t flush_seq_ = 0;
};

}
