#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace starlight::test {

inline double paired_block_mean_median(const std::vector<double>& control,
                                       const std::vector<double>& treatment,
                                       std::size_t blocks = 5) {
    if (control.empty() || control.size() != treatment.size() || blocks < 3 ||
        blocks % 2 == 0 || control.size() % blocks != 0) {
        throw std::invalid_argument("paired event samples need equal nonempty sizes and complete odd blocks");
    }
    const std::size_t width = control.size() / blocks;
    std::vector<double> means;
    means.reserve(blocks);
    for (std::size_t b = 0; b < blocks; ++b) {
        double sum = 0;
        for (std::size_t j = 0; j < width; ++j) {
            const auto i = b * width + j;
            if (!std::isfinite(control[i]) || !std::isfinite(treatment[i])) {
                throw std::invalid_argument("non-finite CUDA event sample");
            }
            sum += treatment[i] - control[i];
        }
        means.push_back(sum / static_cast<double>(width));
    }
    std::sort(means.begin(), means.end());
    return means[means.size() / 2];
}

}
