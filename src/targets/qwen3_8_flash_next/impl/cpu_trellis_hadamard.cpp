#include "cpu_trellis_hadamard.hpp"

#include <cmath>
#include <mutex>

namespace starlight::flash_next::trellis {
namespace {

std::mutex g_mu;
int g_block = 0;
std::map<int, std::vector<float>> g_signs;

}

void trellis_host_set_rotation(int block, const int* widths, const float* const* signs, int n_widths) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_block = block;
    g_signs.clear();
    for (int i = 0; i < n_widths; ++i) {
        if (widths[i] <= 0 || signs[i] == nullptr) continue;
        g_signs[widths[i]] = std::vector<float>(signs[i], signs[i] + widths[i]);
    }
}

const float* trellis_host_signs(int width) noexcept {
    const auto it = g_signs.find(width);
    return it == g_signs.end() ? nullptr : it->second.data();
}

int trellis_host_block() noexcept { return g_block > 0 ? g_block : 128; }

void trellis_hadamard_rotate(float* x, int n, int block, const float* signs) {
    if (signs)
        for (int i = 0; i < n; ++i) x[i] *= signs[i];
    const float scale = 1.0f / std::sqrt((float) block);
    for (int b0 = 0; b0 < n; b0 += block) {
        float* v = x + b0;
        for (int len = 1; len < block; len <<= 1)
            for (int i = 0; i < block; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const float a = v[j], c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
        for (int i = 0; i < block; ++i) v[i] *= scale;
    }
}

}
