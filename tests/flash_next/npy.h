#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace flash_next_test {

struct Npy {
    std::vector<std::int64_t> shape;
    std::string descr;
    std::vector<unsigned char> bytes;
    std::size_t count() const {
        std::size_t n = 1;
        for (auto d : shape) n *= static_cast<std::size_t>(d);
        return n;
    }
    std::vector<float> f32() const {
        if (descr != "<f4") throw std::runtime_error("npy: expected <f4, got " + descr);
        std::vector<float> v(count());
        std::memcpy(v.data(), bytes.data(), v.size() * sizeof(float));
        return v;
    }
    std::vector<std::int32_t> i32() const {
        std::vector<std::int32_t> v(count());
        if (descr == "<i4") std::memcpy(v.data(), bytes.data(), v.size() * 4);
        else if (descr == "<i8") {
            for (std::size_t i = 0; i < v.size(); ++i) {
                std::int64_t x;
                std::memcpy(&x, bytes.data() + i * 8, 8);
                v[i] = static_cast<std::int32_t>(x);
            }
        } else throw std::runtime_error("npy: expected <i4/<i8, got " + descr);
        return v;
    }
};

inline Npy load_npy(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("npy: cannot open " + path);
    unsigned char magic[10];
    if (std::fread(magic, 1, 10, f) != 10 || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        std::fclose(f);
        throw std::runtime_error("npy: bad magic in " + path);
    }
    const int major = magic[6];
    std::size_t hlen = magic[8] | (static_cast<std::size_t>(magic[9]) << 8);
    if (major != 1) {
        std::fclose(f);
        throw std::runtime_error("npy: only version 1.0 supported: " + path);
    }
    std::string header(hlen, '\0');
    if (std::fread(header.data(), 1, hlen, f) != hlen) {
        std::fclose(f);
        throw std::runtime_error("npy: short header in " + path);
    }
    Npy a;
    auto field = [&](const std::string& key) {
        const auto p = header.find(key);
        if (p == std::string::npos) throw std::runtime_error("npy: no '" + key + "' in " + path);
        return p + key.size();
    };
    {
        auto p = field("'descr':");
        const auto q1 = header.find('\'', p), q2 = header.find('\'', q1 + 1);
        a.descr = header.substr(q1 + 1, q2 - q1 - 1);
    }
    if (header.find("'fortran_order': False") == std::string::npos) throw std::runtime_error("npy: fortran order unsupported: " + path);
    {
        auto p = field("'shape':");
        const auto l = header.find('(', p), r = header.find(')', l);
        std::string s = header.substr(l + 1, r - l - 1);
        std::size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && (s[i] == ' ' || s[i] == ',')) ++i;
            if (i >= s.size()) break;
            std::size_t j = i;
            while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
            a.shape.push_back(std::stoll(s.substr(i, j - i)));
            i = j;
        }
    }
    std::size_t item = a.descr == "<f4" || a.descr == "<i4" ? 4 : (a.descr == "<i8" ? 8 : 0);
    if (!item) {
        std::fclose(f);
        throw std::runtime_error("npy: unsupported dtype " + a.descr);
    }
    a.bytes.resize(a.count() * item);
    if (!a.bytes.empty() && std::fread(a.bytes.data(), 1, a.bytes.size(), f) != a.bytes.size()) {
        std::fclose(f);
        throw std::runtime_error("npy: short data in " + path);
    }
    std::fclose(f);
    return a;
}

}
