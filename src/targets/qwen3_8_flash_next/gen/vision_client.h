#pragma once

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "serve_image.h"

extern char** environ;

namespace starlight::flash_next::serve {

class VisionClient {
public:
    struct Options {
        std::string helper;
        std::string mmproj;
        int threads = 6;
        int max_tokens = 1024;
        int min_tokens = 16;
        std::size_t cache_bytes = std::size_t(256) << 20;
        int ready_timeout_s = 180, encode_timeout_s = 600;
        bool pre = false;
    };

    struct Decoded {
        int nx = 0, ny = 0, H = 0, W = 0;
        double ms = 0;
        std::vector<float> img;
    };
    enum class ChipResult { Ok, Skipped, Failed };
    using ChipEncoder = std::function<ChipResult(const Decoded&, std::shared_ptr<ImageEmb>& out, std::string& why)>;

    explicit VisionClient(Options o) : opt_(std::move(o)) {}
    ~VisionClient() { stop(); }
    VisionClient(const VisionClient&) = delete;
    VisionClient& operator=(const VisionClient&) = delete;

    bool start(std::string& err) {
        std::lock_guard<std::mutex> lk(m_);
        return spawn_locked(err);
    }
    int n_embd() const { return n_embd_; }

    void set_chip(ChipEncoder f, bool compare) {
        std::lock_guard<std::mutex> lk(m_);
        chip_ = std::move(f);
        chip_compare_ = compare;
        chip_off_ = false;
    }
    bool chip_active() {
        std::lock_guard<std::mutex> lk(m_);
        return chip_ && !chip_off_;
    }

    bool encode(const std::string& bytes, std::shared_ptr<const ImageEmb>& out, std::string& err) {
        const std::uint64_t key = hash_bytes(bytes);
        std::lock_guard<std::mutex> lk(m_);
        if (auto it = cache_.find(key); it != cache_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.pos);
            out = it->second.emb;
            return true;
        }
        if (bytes.empty()) {
            err = "the picture is empty";
            return false;
        }
        if (chip_ && !chip_off_) {
            if (std::shared_ptr<ImageEmb> e = chip_locked(bytes, key)) {
                insert_locked(key, e);
                out = e;
                return true;
            }
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (pid_ < 0 && !spawn_locked(err)) return false;
            bool transport_failed = false;
            std::shared_ptr<ImageEmb> e = ask_locked(bytes, err, transport_failed);
            if (e) {
                e->key = key;
                insert_locked(key, e);
                out = e;
                return true;
            }
            if (!transport_failed) return false;
            stop_locked();
            if (attempt == 1) err = "the image encoder stopped working: " + err;
        }
        return false;
    }

    void stop() {
        std::lock_guard<std::mutex> lk(m_);
        stop_locked();
    }

private:
    struct Entry {
        std::shared_ptr<const ImageEmb> emb;
        std::list<std::uint64_t>::iterator pos;
    };

    static std::uint64_t hash_bytes(const std::string& s) {
        std::uint64_t h = 1469598103934665603ull;
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ull;
        }
        h ^= static_cast<std::uint64_t>(s.size()) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 32;
        return h;
    }

    void insert_locked(std::uint64_t key, const std::shared_ptr<ImageEmb>& e) {
        const std::size_t bytes = e->rows.size() * sizeof(float);
        if (bytes > opt_.cache_bytes) return;
        lru_.push_front(key);
        cache_[key] = Entry{e, lru_.begin()};
        cache_used_ += bytes;
        while (cache_used_ > opt_.cache_bytes && lru_.size() > 1) {
            const std::uint64_t victim = lru_.back();
            lru_.pop_back();
            auto it = cache_.find(victim);
            cache_used_ -= it->second.emb->rows.size() * sizeof(float);
            cache_.erase(it);
        }
    }

    static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    static bool read_exact(int fd, void* buf, std::size_t n, double deadline) {
        char* p = static_cast<char*>(buf);
        while (n > 0) {
            const double left = deadline - now_s();
            if (left <= 0) return false;
            pollfd pf{fd, POLLIN, 0};
            const int r = ::poll(&pf, 1, static_cast<int>(std::min(left, 1.0) * 1000) + 1);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) continue;
            const ssize_t k = ::read(fd, p, n);
            if (k < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                return false;
            }
            if (k == 0) return false;
            p += k;
            n -= static_cast<std::size_t>(k);
        }
        return true;
    }
    static bool read_line(int fd, std::string& line, double deadline) {
        line.clear();
        for (;;) {
            char c;
            if (!read_exact(fd, &c, 1, deadline)) return false;
            if (c == '\n') return true;
            line += c;
            if (line.size() > 4096) return false;
        }
    }
    static bool write_all(int fd, const void* buf, std::size_t n) {
        const char* p = static_cast<const char*>(buf);
        while (n > 0) {
            const ssize_t k = ::write(fd, p, n);
            if (k < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            p += k;
            n -= static_cast<std::size_t>(k);
        }
        return true;
    }

    bool spawn_locked(std::string& err) {
        if (opt_.helper.empty() || ::access(opt_.helper.c_str(), X_OK) != 0) {
            err = "the image encoder program is missing or not executable: '" + opt_.helper + "'";
            return false;
        }
        if (opt_.mmproj.empty() || ::access(opt_.mmproj.c_str(), R_OK) != 0) {
            err = "the model's image file is missing: '" + opt_.mmproj + "'";
            return false;
        }
        ::signal(SIGPIPE, SIG_IGN);
        int to_child[2], from_child[2];
        if (::pipe2(to_child, O_CLOEXEC) != 0) {
            err = std::string("pipe: ") + std::strerror(errno);
            return false;
        }
        if (::pipe2(from_child, O_CLOEXEC) != 0) {
            err = std::string("pipe: ") + std::strerror(errno);
            ::close(to_child[0]);
            ::close(to_child[1]);
            return false;
        }
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, to_child[0], 0);
        posix_spawn_file_actions_adddup2(&fa, from_child[1], 1);
        std::vector<std::string> a = {opt_.helper, "--mmproj", opt_.mmproj, "--threads", std::to_string(opt_.threads), "--max-tokens", std::to_string(opt_.max_tokens), "--min-tokens", std::to_string(opt_.min_tokens)};
        if (opt_.pre) a.push_back("--pre");
        std::vector<char*> argv;
        for (auto& s : a) argv.push_back(s.data());
        argv.push_back(nullptr);
        pid_t pid = -1;
        const int rc = ::posix_spawn(&pid, opt_.helper.c_str(), &fa, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&fa);
        ::close(to_child[0]);
        ::close(from_child[1]);
        if (rc != 0) {
            err = std::string("cannot start the image encoder: ") + std::strerror(rc);
            ::close(to_child[1]);
            ::close(from_child[0]);
            return false;
        }
        pid_ = pid;
        to_ = to_child[1];
        from_ = from_child[0];
        std::string line;
        if (!read_line(from_, line, now_s() + opt_.ready_timeout_s) || line.compare(0, 6, "READY ") != 0) {
            err = "the image encoder did not become ready (see its messages above)";
            stop_locked();
            return false;
        }
        int ne = 0, th = 0, mt = 0;
        if (std::sscanf(line.c_str(), "READY %d %d %d", &ne, &th, &mt) != 3 || ne <= 0) {
            err = "the image encoder's ready line is not understood: " + line;
            stop_locked();
            return false;
        }
        n_embd_ = ne;
        pre_ok_ = line.find(" PRE", 6) != std::string::npos;
        std::fprintf(stderr, "serve: image encoder ready (pid %d, %d threads, up to %d rows per picture, %d-wide rows%s)\n", static_cast<int>(pid_), th, mt, ne, pre_ok_ ? ", PRE for the chip reader" : "");
        if (opt_.pre && !pre_ok_) std::fprintf(stderr, "serve: the image encoder has no PRE verb (an older flash_vision_cpu): the picture reader on the chips cannot be used with it, the CPU reader reads every picture\n");
        return true;
    }

    void stop_locked() {
        if (to_ >= 0) {
            const char q[] = "QUIT\n";
            (void)!::write(to_, q, sizeof(q) - 1);
            ::close(to_);
            to_ = -1;
        }
        if (from_ >= 0) {
            ::close(from_);
            from_ = -1;
        }
        if (pid_ > 0) {
            for (int i = 0; i < 50; ++i) {
                int st = 0;
                if (::waitpid(pid_, &st, WNOHANG) != 0) {
                    pid_ = -1;
                    break;
                }
                ::usleep(20000);
            }
            if (pid_ > 0) {
                ::kill(pid_, SIGKILL);
                int st = 0;
                ::waitpid(pid_, &st, 0);
                pid_ = -1;
            }
        }
    }

    bool pre_locked(const std::string& bytes, Decoded& d, std::string& err, bool& transport) {
        transport = false;
        const std::string head = "PRE " + std::to_string(bytes.size()) + "\n";
        if (!write_all(to_, head.data(), head.size()) || !write_all(to_, bytes.data(), bytes.size())) {
            transport = true;
            err = "writing the picture to the helper failed";
            return false;
        }
        const double deadline = now_s() + opt_.encode_timeout_s;
        std::string line;
        if (!read_line(from_, line, deadline)) {
            transport = true;
            err = "no answer from the helper";
            return false;
        }
        if (line.compare(0, 4, "ERR ") == 0) {
            err = line.substr(4);
            return false;
        }
        int nx = 0, ny = 0, H = 0, W = 0;
        double ms = 0;
        if (std::sscanf(line.c_str(), "PREOK %d %d %d %d %lf", &nx, &ny, &H, &W, &ms) != 5 || nx < 1 || ny < 1 || nx * ny > 65536 || H != 32 * ny || W != 32 * nx) {
            transport = true;
            err = "the helper's answer is not understood: " + line;
            return false;
        }
        d.nx = nx;
        d.ny = ny;
        d.H = H;
        d.W = W;
        d.ms = ms;
        d.img.resize(static_cast<std::size_t>(3) * static_cast<std::size_t>(H) * static_cast<std::size_t>(W));
        if (!read_exact(from_, d.img.data(), d.img.size() * sizeof(float), deadline)) {
            transport = true;
            err = "the decoded picture was cut short";
            return false;
        }
        return true;
    }

    std::shared_ptr<ImageEmb> chip_locked(const std::string& bytes, std::uint64_t key) {
        std::string err;
        if (pid_ < 0 && !spawn_locked(err)) return nullptr;
        if (!pre_ok_) return nullptr;
        Decoded d;
        bool transport = false;
        const double t0 = now_s();
        if (!pre_locked(bytes, d, err, transport)) {
            if (transport) stop_locked();
            std::fprintf(stderr, "serve: picture reader on the chips: the helper did not hand over the decoded picture (%s): the CPU reader takes this picture\n", err.c_str());
            return nullptr;
        }
        const double t_pre = now_s() - t0;
        std::shared_ptr<ImageEmb> e;
        std::string why;
        const ChipResult r = chip_(d, e, why);
        if (r != ChipResult::Ok || !e) {
            if (r == ChipResult::Failed) {
                chip_off_ = true;
                std::fprintf(stderr, "serve: picture reader on the chips FAILED (%s): it is OFF for the rest of this run, the CPU reader takes every picture\n", why.c_str());
            } else {
                std::fprintf(stderr, "serve: picture reader on the chips did not take this picture (%s): the CPU reader takes it\n", why.c_str());
            }
            return nullptr;
        }
        e->key = key;
        std::fprintf(stderr, "serve: picture read on the chips: %d x %d rows, %.0f ms in all (the helper's decode %.0f ms, the chips %.0f ms)\n", e->nx, e->ny, 1000.0 * (now_s() - t0), 1000.0 * t_pre, e->encode_ms);
        if (chip_compare_) {
            bool transport2 = false;
            std::string cerr;
            std::shared_ptr<ImageEmb> ref = ask_locked(bytes, cerr, transport2);
            if (transport2) stop_locked();
            if (!ref || ref->n != e->n || ref->n_embd != e->n_embd) {
                std::fprintf(stderr, "serve: chip picture check: NOT COMPARED (%s)\n", ref ? "the two readers' grids differ" : cerr.c_str());
            } else {
                double num = 0, den = 0, lowest = 1.0;
                int under = 0;
                const std::size_t D = static_cast<std::size_t>(e->n_embd);
                for (int i = 0; i < e->n; ++i) {
                    double dot = 0, na = 0, nb = 0;
                    for (std::size_t k = 0; k < D; ++k) {
                        const double a = e->rows[static_cast<std::size_t>(i) * D + k], b = ref->rows[static_cast<std::size_t>(i) * D + k];
                        num += (a - b) * (a - b);
                        den += b * b;
                        dot += a * b;
                        na += a * a;
                        nb += b * b;
                    }
                    const double cs = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
                    lowest = std::min(lowest, cs);
                    if (!(cs >= 0.99)) ++under;
                }
                std::fprintf(stderr, "serve: chip picture check: %d rows: against the CPU reader's rows relative L2 %.4f, lowest row cosine %.4f, rows under cosine 0.99: %d\n", e->n, den > 0 ? std::sqrt(num / den) : -1.0, lowest, under);
            }
        }
        return e;
    }

    std::shared_ptr<ImageEmb> ask_locked(const std::string& bytes, std::string& err, bool& transport) {
        transport = false;
        const std::string head = "ENC " + std::to_string(bytes.size()) + "\n";
        if (!write_all(to_, head.data(), head.size()) || !write_all(to_, bytes.data(), bytes.size())) {
            transport = true;
            err = "writing the picture to the encoder failed";
            return nullptr;
        }
        const double deadline = now_s() + opt_.encode_timeout_s;
        std::string line;
        if (!read_line(from_, line, deadline)) {
            transport = true;
            err = "no answer from the encoder";
            return nullptr;
        }
        if (line.compare(0, 4, "ERR ") == 0) {
            err = line.substr(4);
            return nullptr;
        }
        int n = 0, nx = 0, ny = 0, ne = 0, npos = 0;
        double ms = 0;
        if (std::sscanf(line.c_str(), "OK %d %d %d %d %d %lf", &n, &nx, &ny, &ne, &npos, &ms) != 6 || n < 1 || n > 65536 || nx < 1 || ny < 1 || nx * ny != n || ne != n_embd_) {
            transport = true;
            err = "the encoder's answer is not understood: " + line;
            return nullptr;
        }
        auto e = std::make_shared<ImageEmb>();
        e->n = n;
        e->nx = nx;
        e->ny = ny;
        e->n_embd = ne;
        e->encode_ms = ms;
        e->rows.resize(static_cast<std::size_t>(n) * ne);
        if (!read_exact(from_, e->rows.data(), e->rows.size() * sizeof(float), deadline)) {
            transport = true;
            err = "the encoder's rows were cut short";
            return nullptr;
        }
        return e;
    }

    Options opt_;
    std::mutex m_;
    pid_t pid_ = -1;
    int to_ = -1, from_ = -1, n_embd_ = 0;
    bool pre_ok_ = false;
    ChipEncoder chip_;
    bool chip_compare_ = false, chip_off_ = false;
    std::list<std::uint64_t> lru_;
    std::unordered_map<std::uint64_t, Entry> cache_;
    std::size_t cache_used_ = 0;
};

}
