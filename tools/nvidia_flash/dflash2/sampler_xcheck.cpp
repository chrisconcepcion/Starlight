#include <cstdio>
#include <vector>

#include "sampler.h"

int main() {
    unsigned long long seed, index;
    double T, top_p;
    int k;
    while (std::scanf("%llu %llu %lf %lf %d", &seed, &index, &T, &top_p, &k) == 5) {
        std::vector<int> ids(k);
        std::vector<float> adj(k);
        for (int j = 0; j < k; ++j) {
            float a;
            std::scanf("%d %f", &ids[j], &a);
            adj[j] = a;
        }
        starlight::flash_next::SamplerOptions o;
        o.temperature = static_cast<float>(T);
        o.top_p = static_cast<float>(top_p);
        std::printf("%d\n", starlight::flash_next::sample_from_ranked_g(ids.data(), adj.data(), k, o, seed, index));
    }
    return 0;
}
