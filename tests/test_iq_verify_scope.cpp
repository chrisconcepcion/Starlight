#include "ops/common/iq_verify_scope.h"
#include <cstdio>
#include <stdexcept>
#include <thread>

int main() {
    using namespace starlight::ops;
    int checks = 0, bad = 0;
    const auto check = [&](bool ok, const char* label) {
        ++checks;
        if (!ok) { ++bad; std::fprintf(stderr, "FAIL %s\n", label); }
    };
    check(!iq_verify_canonical_k(), "ordinary/prefill default is unscoped");
    {
        IqVerifyCanonicalKScope a;
        check(iq_verify_canonical_k(), "explicit verify enters");
        { IqVerifyCanonicalKScope b; check(iq_verify_canonical_k(), "nested verify"); }
        check(iq_verify_canonical_k(), "nested exit preserves outer");
        bool child_initial = true, child_inside = false, child_after = true;
        std::thread child([&] {
            child_initial = iq_verify_canonical_k();
            { IqVerifyCanonicalKScope c; child_inside = iq_verify_canonical_k(); }
            child_after = iq_verify_canonical_k();
        });
        child.join();
        check(!child_initial, "another rank does not inherit intent");
        check(child_inside && !child_after, "other thread owns its own scope");
        check(iq_verify_canonical_k(), "other thread cannot clear this rank");
    }
    check(!iq_verify_canonical_k(), "verify exit leaves chain/hook unscoped");
    try { IqVerifyCanonicalKScope a; throw std::runtime_error("fixture"); }
    catch (const std::runtime_error&) {}
    check(!iq_verify_canonical_k(), "exception unwinds intent");
    std::printf("IQ verify scope: %d checks, %d failures\n", checks, bad);
    return bad ? 1 : 0;
}
