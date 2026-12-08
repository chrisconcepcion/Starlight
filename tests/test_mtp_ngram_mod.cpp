#include "runtime/tp2/mtp_ngram_mod.h"

#undef NDEBUG

#include <cassert>
#include <cstdio>
#include <vector>

using starlight::runtime::tp2::MtpNgramMod;

static void test_add_get(void) {
    MtpNgramMod mod(3, 1024);
    const int seq[] = {1, 2, 3, 4};
    mod.add(seq);
    assert(mod.get(seq) == 4);
    const int miss[] = {1, 2, 9};
    assert(mod.get(miss) == MtpNgramMod::EMPTY);
    assert(mod.get_used() == 1);
}

static void test_idx_stable(void) {
    MtpNgramMod mod(3, 1024);
    const int g[] = {5, 6, 7, 8};
    const std::size_t i = mod.idx(g);
    assert(i == mod.idx(g));
    assert(i < 1024);
}

static void test_roll_chain(void) {
    MtpNgramMod mod(3, 65536);
    for (int i = 1; i <= 19; ++i) {
        const int seq[] = {i, i + 1, i + 2, i + 3};
        mod.add(seq);
    }
    std::vector<int> history(20);
    for (int i = 0; i < 20; ++i) { history[i] = i + 1; }
    std::vector<int> out;
    const int produced = mod.roll(history, 19, 2, 10, out);
    assert(produced == 2);
    assert(out.size() == 2);
    assert(out[0] == 21);
    assert(out[1] == 22);
}

static void test_roll_ceiling(void) {
    MtpNgramMod mod(3, 65536);
    for (int i = 1; i <= 19; ++i) {
        const int seq[] = {i, i + 1, i + 2, i + 3};
        mod.add(seq);
    }
    std::vector<int> history(20);
    for (int i = 0; i < 20; ++i) { history[i] = i + 1; }
    std::vector<int> out;
    const int produced = mod.roll(history, 19, 2, 1, out);
    assert(produced == 1);
    assert(out.size() == 1 && out[0] == 21);
}

static void test_roll_miss(void) {
    MtpNgramMod mod(3, 65536);
    const int seq[] = {1, 2, 3, 4};
    mod.add(seq);
    std::vector<int> history = {1, 2, 3, 4};
    std::vector<int> out;
    const int produced = mod.roll(history, 2, 2, 10, out);
    assert(produced == 1);
    assert(out.size() == 1 && out[0] == 4);
}

static void test_roll_stuck_loop_guard(void) {
    MtpNgramMod mod(3, 65536);
    const int a[] = {1, 2, 3, 1};
    const int b[] = {2, 3, 1, 1};
    mod.add(a);
    mod.add(b);
    std::vector<int> history = {1, 2, 3};
    std::vector<int> out;
    const int produced = mod.roll(history, 2, 2, 10, out);
    assert(produced == 1);
    assert(out.size() == 1 && out[0] == 1);
}

int main(void) {
    test_add_get();
    test_idx_stable();
    test_roll_chain();
    test_roll_ceiling();
    test_roll_miss();
    test_roll_stuck_loop_guard();

    std::printf("test-mtp-ngram-mod: all tests OK\n\n");
    return 0;
}
