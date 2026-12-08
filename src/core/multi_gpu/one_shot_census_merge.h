#pragma once
namespace starlight::multi_gpu {

#ifdef __CUDACC__
#define CENSUS_FN __host__ __device__ constexpr
#else
#define CENSUS_FN constexpr
#endif

struct CensusCand {
    float val;
    int tok;
};

CENSUS_FN bool census_better(CensusCand a, CensusCand b) noexcept {
    return b.tok < 0 || a.val > b.val || (a.val == b.val && a.tok < b.tok);
}

struct CensusRow {
    int chosen_tok;
    float chosen_val;
    int rival_tok;
    float rival_val;
};

CENSUS_FN void census_take2(CensusCand& first, CensusCand& second, CensusCand c) noexcept {
    if (c.tok < 0) { return; }
    if (census_better(c, first)) {
        second = first;
        first  = c;
    } else if (c.tok != first.tok && census_better(c, second)) {
        second = c;
    }
}

CENSUS_FN CensusRow merge_census(CensusCand my_win, CensusCand my_riv, CensusCand peer_win,
                                 CensusCand peer_riv) noexcept {
    CensusCand first{0.f, -1}, second{0.f, -1};
    census_take2(first, second, my_win);
    census_take2(first, second, my_riv);
    census_take2(first, second, peer_win);
    census_take2(first, second, peer_riv);
    if (second.tok < 0) { second = first; }
    return CensusRow{first.tok, first.val, second.tok, second.val};
}

}
