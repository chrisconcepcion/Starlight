#pragma once

#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

namespace starlight::flash_next::tools {

using ojson = nlohmann::ordered_json;

inline void py_dumps_into(const ojson& j, std::string& out) {
    switch (j.type()) {
        case ojson::value_t::object: {
            out += '{';
            bool first = true;
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (!first) out += ", ";
                first = false;
                out += ojson(it.key()).dump(-1, ' ', false, ojson::error_handler_t::replace);
                out += ": ";
                py_dumps_into(it.value(), out);
            }
            out += '}';
            break;
        }
        case ojson::value_t::array: {
            out += '[';
            bool first = true;
            for (const auto& e : j) {
                if (!first) out += ", ";
                first = false;
                py_dumps_into(e, out);
            }
            out += ']';
            break;
        }
        default:
            out += j.dump(-1, ' ', false, ojson::error_handler_t::replace);
    }
}

inline std::string py_dumps(const ojson& j) {
    std::string out;
    py_dumps_into(j, out);
    return out;
}

inline std::vector<std::pair<std::string, std::string>> tool_args(const ojson& arguments, const std::string& fn) {
    ojson obj;
    if (arguments.is_null()) {
        obj = ojson::object();
    } else if (arguments.is_string()) {
        const std::string s = arguments.get<std::string>();
        bool blank = true;
        for (unsigned char c : s)
            if (!(c == ' ' || c == '\t' || c == '\n' || c == '\r')) blank = false;
        if (blank) obj = ojson::object();
        else {
            try {
                obj = ojson::parse(s);
            } catch (const std::exception& e) {
                throw std::invalid_argument("tool call arguments for function '" + fn + "' are not valid JSON: " + e.what());
            }
        }
    } else {
        obj = arguments;
    }
    if (!obj.is_object()) throw std::invalid_argument("tool call arguments for function '" + fn + "' must be a JSON object");
    std::vector<std::pair<std::string, std::string>> out;
    for (auto it = obj.begin(); it != obj.end(); ++it) out.emplace_back(it.key(), it.value().is_string() ? it.value().get<std::string>() : py_dumps(it.value()));
    return out;
}

inline std::string new_call_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    char buf[40];
    std::snprintf(buf, sizeof buf, "call_%016llx%08x", static_cast<unsigned long long>(rng()), static_cast<unsigned>(rng()));
    return buf;
}

}
