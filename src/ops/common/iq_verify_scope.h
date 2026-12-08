#pragma once

namespace starlight::ops {

inline int& iq_verify_scope_depth() noexcept {
    static thread_local int depth = 0;
    return depth;
}

class IqVerifyCanonicalKScope {
public:
    IqVerifyCanonicalKScope() noexcept { ++iq_verify_scope_depth(); }
    ~IqVerifyCanonicalKScope() { --iq_verify_scope_depth(); }
    IqVerifyCanonicalKScope(const IqVerifyCanonicalKScope&) = delete;
    IqVerifyCanonicalKScope& operator=(const IqVerifyCanonicalKScope&) = delete;
};

inline bool iq_verify_canonical_k() noexcept { return iq_verify_scope_depth() != 0; }

}
