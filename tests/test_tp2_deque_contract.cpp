#include <cassert>
#include <deque>
#include <iostream>
#include <vector>

struct MockAllocation {
    int id;
    int payload[32];
    explicit MockAllocation(int i) : id(i) {
        for (int k = 0; k < 32; ++k) payload[k] = i * 100 + k;
    }
};

int main() {
    std::cout << "[T1] Testing container contract: std::vector vs std::deque pointer stability...\n";

    {
        std::vector<MockAllocation> vec;
        vec.reserve(1);
        vec.emplace_back(0);
        const MockAllocation* first_addr = &vec[0];

        vec.emplace_back(1);
        vec.emplace_back(2);

        if (&vec[0] == first_addr) {
            std::cout << "[T1] Note: vector happened not to move (unexpected without larger capacity).\n";
        } else {
            std::cout << "[T1] Confirmed: std::vector moved from " << first_addr << " to " << &vec[0]
                      << " (proves dangling pointer hazard if used for lane_allocs).\n";
        }
    }

    {
        std::deque<MockAllocation> deq;
        std::vector<const MockAllocation*> tracked_addrs;

        for (int lane = 0; lane < 16; ++lane) {
            deq.emplace_back(lane);
            tracked_addrs.push_back(&deq.back());

            for (int i = 0; i <= lane; ++i) {
                if (&deq[static_cast<std::size_t>(i)] != tracked_addrs[static_cast<std::size_t>(i)]) {
                    std::cerr << "FAIL [T1]: std::deque invalidated pointer for element " << i
                              << " at size " << (lane + 1) << "!\n";
                    return 1;
                }
                if (deq[static_cast<std::size_t>(i)].id != i) {
                    std::cerr << "FAIL [T1]: corrupted content in deque element " << i << "!\n";
                    return 1;
                }
            }
        }
        std::cout << "[T1] Confirmed: std::deque maintained 100% address stability across 16 lane additions.\n";
    }

    std::cout << "=== [T1] PASS: deque-dangle canary contract GREEN ===\n";
    return 0;
}
