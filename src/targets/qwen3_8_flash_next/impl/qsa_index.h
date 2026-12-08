#pragma once

#include <cstddef>
#include <cstdint>

namespace starlight::flash_next::qidx {

constexpr int kRatio = 4;
constexpr int kDim = 128;
constexpr int kHeads = 4;
constexpr int kRot = 64;
constexpr int kTopk = 512;
constexpr int kSelW = kTopk + 1;
constexpr int kRing = 16;
constexpr int kBound = kTopk * kRatio + kRatio - 1;
constexpr int kQkW = (kHeads + 1) * kDim;
constexpr int kUnionTile = 16;
constexpr int kUnionCap = kUnionTile * kSelW;
constexpr int kUnionBlocksMax = 65664;

struct Scratch {
    int rows = 0, srows = 0, work = 0, blocks_cap = 0;
    float* qk = nullptr;
    std::uint16_t *kraw = nullptr, *qi = nullptr, *stage = nullptr;
    std::int32_t *pos = nullptr, *cu = nullptr, *cu_sel = nullptr, *nc = nullptr, *sidx = nullptr, *bt = nullptr, *page = nullptr, *bpos = nullptr;
    float* score = nullptr;
    std::int32_t *sel = nullptr, *nsel = nullptr, *seqused = nullptr;
    std::int32_t *ublk = nullptr, *nU = nullptr;
    std::uint32_t* rmask = nullptr;
    int utiles = 0, mw = 0;
    void* sel_scratch = nullptr;
    std::size_t sel_scratch_bytes = 0;
};

std::size_t scratch_bytes(int rows, int srows, int max_ctx);
void scratch_init(Scratch& s, void* base, int rows, int srows, int max_ctx, void* stream);

void project(const std::uint16_t* w, const float* x, int T, int n_in, Scratch& s, void* stream, bool keys_only = false);
void prep(const float* qnorm, int T, int pos0, float eps, float theta, Scratch& s, void* stream, bool keys_only = false);
bool update(std::uint16_t* bk, std::uint16_t* ring, const float* knorm, int T, int pos0, float eps, float theta, Scratch& s, void* stream);
bool select(const std::uint16_t* bk, int row0, int n, int blocks, Scratch& s, void* stream, int out0 = 0);
bool union_tiles(Scratch& s, int n_rows, int blocks, void* stream);

bool recall(const float* q, const void* kc, const void* ksc, const Scratch& s, int sel_row0, int nrows, int first_pos, int H, int KV, int max_ctx, float* out, void* stream);

}
