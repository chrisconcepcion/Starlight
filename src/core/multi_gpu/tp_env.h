#pragma once
#include <cstdlib>

namespace starlight {

inline bool env_flag(const char* name, bool default_value) {
    if (const char* v = std::getenv(name)) {
        return v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T';
    }
    return default_value;
}

}
