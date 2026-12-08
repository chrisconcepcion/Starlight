#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace starlight::ops::kvarn {

struct KvarnKTile {
    int D = 128;
    int G = 128;
    int k_bits = 4;
    std::vector<std::uint8_t> q_packed;
    std::vector<float> s_col_K;
    std::vector<float> zp_K;
    std::vector<float> s_row_K;
};

struct KvarnVTile {
    int G = 128;
    int D = 128;
    int v_bits = 2;
    std::vector<std::uint8_t> q_packed;
    std::vector<float> s_row_V;
    std::vector<float> zp_V;
    std::vector<float> s_col_V;
};

void fwht(float* data, int D);

void sinkhorn_balance_log(const float* in_data, int R, int C,
                          float* balanced_out, float* r_log_out, float* c_log_out,
                          int max_iters = 16);

KvarnKTile quantize_k_tile(const float* in_k, int D, int G, int bits = 4);
void dequantize_k_tile(const KvarnKTile& tile, float* out_k);

KvarnVTile quantize_v_tile(const float* in_v, int G, int D, int bits = 2);
void dequantize_v_tile(const KvarnVTile& tile, float* out_v);

}
