#include "cpu_miss.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "artifact/gguf_reader.h"

using namespace starlight::flash_next::cpumiss;

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.gguf [layer ...]\n", argv[0]);
        return 2;
    }
    Executor* ex = Executor::instance();
    if (!ex) return 1;
    auto gg = starlight::artifact::GgufModel::open(std::vector<std::filesystem::path>{argv[1]});
    std::vector<int> layers;
    for (int i = 2; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
    if (layers.empty()) layers = {0, 1, 4, 7, 17, 37};
    const int D = 2560, FF = 640;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int L : layers) {
        const auto* tg = gg.find("blk." + std::to_string(L) + ".ffn_gate_exps.weight");
        const auto* tu = gg.find("blk." + std::to_string(L) + ".ffn_up_exps.weight");
        const auto* td = gg.find("blk." + std::to_string(L) + ".ffn_down_exps.weight");
        if (!tg || !tu || !td) continue;
        Shape sh;
        sh.gu_type = int(tg->type_id);
        sh.d_type = int(td->type_id);
        sh.D = D;
        sh.FF = FF;
        sh.gu_row = tg->row_bytes();
        sh.d_row = td->row_bytes();
        if (!ex->supports(sh.gu_type, sh.d_type, D, FF)) {
            std::printf("layer %d: %s + %s not supported\n", L, tg->type_name.c_str(), td->type_name.c_str());
            continue;
        }
        const std::size_t gb = tg->nbytes / 512, db = td->nbytes / 512;
        std::printf("layer %2d  %-8s + %-6s  (%d pool threads)\n", L, tg->type_name.c_str(), td->type_name.c_str(), ex->threads());
        for (int ncallers : {1, 4}) {
            for (int np : {1, 2, 3, 4, 6}) {
                const int iters = 200;
                std::vector<std::vector<double>> lat(static_cast<std::size_t>(ncallers) + 0u);
                std::vector<std::thread> th;
                for (int c = 0; c < ncallers; ++c)
                    th.emplace_back([&, c] {
                        std::mt19937 r(100 + c);
                        std::vector<float> x(std::size_t(4) * D), out(std::size_t(np) * D);
                        std::normal_distribution<float> n2(0.f, 1.f);
                        for (auto& v : x) v = n2(r);
                        Call call;
                        for (int it = 0; it < iters + 20; ++it) {
                            std::vector<PairSpec> ps(static_cast<std::size_t>(np) + 0u);
                            for (int p = 0; p < np; ++p) {
                                const int e = int(r() % 512);
                                ps[std::size_t(p)].gate = tg->data + std::size_t(e) * gb;
                                ps[std::size_t(p)].up = tu->data + std::size_t(e) * gb;
                                ps[std::size_t(p)].down = td->data + std::size_t(e) * db;
                                ps[std::size_t(p)].token = p % 4;
                                ps[std::size_t(p)].out = &out[std::size_t(p) * D];
                            }
                            const double t0 = now_us();
                            ex->run(call, sh, x.data(), ps.data(), np);
                            const double t1 = now_us();
                            if (it >= 20) lat[std::size_t(c)].push_back(t1 - t0);
                        }
                    });
                for (auto& t : th) t.join();
                std::vector<double> all;
                for (auto& v : lat) all.insert(all.end(), v.begin(), v.end());
                std::sort(all.begin(), all.end());
                std::printf("   %d caller(s) x %d pair(s): median %6.0f us  p90 %6.0f us\n", ncallers, np, all[all.size() / 2], all[all.size() * 9 / 10]);
            }
        }
    }
    return 0;
}
