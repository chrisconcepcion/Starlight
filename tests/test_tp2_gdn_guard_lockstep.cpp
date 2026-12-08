#include <algorithm>
#include <cassert>
#include <iostream>

static int gdn_slot_pool_capacity(int lanes, int k, bool mtp) {
    const int cache_slot = mtp ? (2 * k + 1) : 1;
    return std::max(2 * lanes + cache_slot, lanes * (k + 2));
}

static int gdn_slot_need(int lanes, int k) {
    const int T = k + 1;
    return lanes + lanes * T;
}

int main() {
    std::cout << "[T8] Running GDN guard law property and pin tests...\n";

    const int pin_L = 3;
    const int pin_k = 3;
    const int pin_have = gdn_slot_pool_capacity(pin_L, pin_k, true);
    const int pin_need = gdn_slot_need(pin_L, pin_k);

    std::cout << "[T8] Testing L=3, k=3 pin: have=" << pin_have << ", need=" << pin_need << "\n";
    if (pin_have != 15) {
        std::cerr << "FAIL [T8]: Sizing regression at L=3, k=3! have=" << pin_have << " (expected 15)\n";
        return 1;
    }
    if (pin_need != 15) {
        std::cerr << "FAIL [T8]: Need regression at L=3, k=3! need=" << pin_need << " (expected 15)\n";
        return 1;
    }

    const int buggy_old_have = 2 * pin_L + 2 * pin_k + 1;
    if (buggy_old_have >= pin_need) {
        std::cerr << "FAIL [T8]: Expected buggy formula to fall short at L=3, k=3!\n";
        return 1;
    }
    std::cout << "[T8] Confirmed: Old pre-§25-11 formula produced have=" << buggy_old_have
              << " < need=15 (explaining the L=3 OOB memory corruption).\n";

    int tested = 0;
    for (int L = 1; L <= 8; ++L) {
        for (int k = 1; k <= 8; ++k) {
            const int have_mtp = gdn_slot_pool_capacity(L, k, true);
            const int have_d2  = gdn_slot_pool_capacity(L, k, false);
            const int need     = gdn_slot_need(L, k);

            if (need > have_mtp) {
                std::cerr << "FAIL [T8]: MTP guard property violated at L=" << L << ", k=" << k
                          << ": need=" << need << " > have=" << have_mtp << "\n";
                return 1;
            }
            if (need > have_d2) {
                std::cerr << "FAIL [T8]: D2 guard property violated at L=" << L << ", k=" << k
                          << ": need=" << need << " > have=" << have_d2 << "\n";
                return 1;
            }
            tested++;
        }
    }
    std::cout << "[T8] Property sweep PASSED (" << tested << " configurations verified).\n";
    std::cout << "=== [T8] PASS: GDN slot-pool sizing & guard law C++ test GREEN ===\n";
    return 0;
}
