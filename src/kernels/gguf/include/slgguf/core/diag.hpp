#pragma once

#include <map>
#include <string>

namespace slgguf::core {

struct Diag {
    bool profile = false;
    bool wait_stats = false;
    bool decode_timing = false;
    std::string draft_log;
    std::map<std::string, double> exp;
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

inline double exp_flag(const char* name, double def = 0.0) {
    const auto& m = diagnostics().exp;
    const auto it = m.find(name);
    return it == m.end() ? def : it->second;
}

}
