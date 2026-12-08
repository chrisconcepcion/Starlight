#include <cstdio>
#define main starlight_shared_host_tier_backing_main
#include "../../../../tests/core/test_host_tier_backing.cu"
#undef main

int main() {
    const int rc = starlight_shared_host_tier_backing_main();
    if (rc == 0) { std::puts("PASS"); }
    return rc;
}
