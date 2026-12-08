#include "targets/qwen3_6/impl/runtime/graph_policy.h"

#include <iostream>

namespace {

using starlight::KvCacheStorage;
using starlight::SpeculativeBackend;
using starlight::targets::qwen3_6::detail::single_device_graphs_allowed;

int g_failures = 0;
int g_checks   = 0;

void expect(bool ok, const char* what, int storage, int backend) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << " (storage=" << storage << " backend=" << backend << ")\n";
    }
}

bool storage_is_host_managed(KvCacheStorage s) {
    switch (s) {
    case KvCacheStorage::KvarnK4V2:
    case KvCacheStorage::KvarnK5V4:
    case KvCacheStorage::KvarnK4V4:
    case KvCacheStorage::KvarnK3V3: return true;
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::Int8Group64:
    case KvCacheStorage::Int4Group64:
    case KvCacheStorage::Nvfp4Group16: return false;
    }
    return false;
}

bool backend_is_eager(SpeculativeBackend b) {
    switch (b) {
    case SpeculativeBackend::DFlash2: return true;
    case SpeculativeBackend::None:
    case SpeculativeBackend::Mtp:
    case SpeculativeBackend::DFlash: return false;
    }
    return false;
}

}

int main() {
    const KvCacheStorage storages[] = {KvCacheStorage::BFloat16,    KvCacheStorage::Int8Group64,
                                       KvCacheStorage::KvarnK4V2,   KvCacheStorage::Int4Group64,
                                       KvCacheStorage::KvarnK5V4,   KvCacheStorage::KvarnK4V4,
                                       KvCacheStorage::KvarnK3V3,   KvCacheStorage::Nvfp4Group16};
    const SpeculativeBackend backends[] = {SpeculativeBackend::None, SpeculativeBackend::Mtp, SpeculativeBackend::DFlash,
                                           SpeculativeBackend::DFlash2};
    for (const KvCacheStorage s : storages) {
        for (const SpeculativeBackend b : backends) {
            const bool want = !storage_is_host_managed(s) || backend_is_eager(b);
            expect(single_device_graphs_allowed(s, b) == want, "single_device_graphs_allowed matches the capturability table",
                   static_cast<int>(s), static_cast<int>(b));
        }
    }
    expect(!single_device_graphs_allowed(KvCacheStorage::KvarnK3V3, SpeculativeBackend::None), "kvarn_k3v3 plain decode is eager at TP1",
           static_cast<int>(KvCacheStorage::KvarnK3V3), static_cast<int>(SpeculativeBackend::None));
    expect(!single_device_graphs_allowed(KvCacheStorage::KvarnK3V3, SpeculativeBackend::Mtp), "kvarn_k3v3 MTP decode is eager at TP1",
           static_cast<int>(KvCacheStorage::KvarnK3V3), static_cast<int>(SpeculativeBackend::Mtp));
    expect(single_device_graphs_allowed(KvCacheStorage::Int4Group64, SpeculativeBackend::Mtp), "q4_0 keeps its graphs",
           static_cast<int>(KvCacheStorage::Int4Group64), static_cast<int>(SpeculativeBackend::Mtp));
    expect(single_device_graphs_allowed(KvCacheStorage::Nvfp4Group16, SpeculativeBackend::Mtp), "nvfp4 keeps its graphs",
           static_cast<int>(KvCacheStorage::Nvfp4Group16), static_cast<int>(SpeculativeBackend::Mtp));
    expect(single_device_graphs_allowed(KvCacheStorage::Int8Group64, SpeculativeBackend::Mtp), "int8 keeps its graphs",
           static_cast<int>(KvCacheStorage::Int8Group64), static_cast<int>(SpeculativeBackend::Mtp));
    if (g_failures != 0) {
        std::cerr << g_failures << " of " << g_checks << " checks FAILED\n";
        return 1;
    }
    std::cout << "single_device_graph_policy_test: ALL PASS (" << g_checks << " checks)\n";
    return 0;
}
