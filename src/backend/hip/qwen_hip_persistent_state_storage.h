#pragma once

#include "backend/hip/qwen_hip_persistent_state.h"

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace starlight::backend::hip::qwen {

class QwenHipPersistentStateStorage {
public:
    static constexpr std::size_t layer_count = 64;
    static constexpr std::size_t split_layer = 32;

    static constexpr std::size_t conv_channels = 10240;
    static constexpr std::size_t state_dim = 128;
    static constexpr std::size_t value_heads = 48;
    static constexpr std::size_t slots = 2;

    static constexpr std::size_t kv_pages = 4;

    static constexpr std::size_t conv_bytes =
        conv_channels * 3 * slots *
        sizeof(std::uint16_t);

    static constexpr std::size_t recurrent_bytes =
        state_dim * state_dim *
        value_heads * slots *
        sizeof(float);

    static constexpr std::size_t kv_plane_bytes =
        std::size_t(256) * 64 * 4 *
        sizeof(std::uint16_t);

    static constexpr std::size_t kv_bytes =
        kv_plane_bytes * kv_pages;

    static constexpr std::size_t block_table_bytes =
        kv_pages * sizeof(std::int32_t);

    QwenHipPersistentStateStorage() = default;

    QwenHipPersistentStateStorage(
        const QwenHipPersistentStateStorage&) = delete;

    QwenHipPersistentStateStorage&
    operator=(
        const QwenHipPersistentStateStorage&) = delete;

    QwenHipPersistentStateStorage(
        QwenHipPersistentStateStorage&&) = delete;

    QwenHipPersistentStateStorage&
    operator=(
        QwenHipPersistentStateStorage&&) = delete;

    ~QwenHipPersistentStateStorage()
    {
        release_noexcept();
    }

    template <class BindingContainer>
    void allocate(
        const BindingContainer& bindings)
    {
        if (allocated_)
            throw std::runtime_error(
                "qwen persistent state already allocated");

        if (bindings.size() != layer_count)
            throw std::runtime_error(
                "qwen persistent state requires 64 layers");

        try {
            for (std::size_t layer = 0;
                 layer < layer_count;
                 ++layer) {

                const int device =
                    layer < split_layer ? 0 : 1;

                check(
                    hipSetDevice(device),
                    "select device for persistent layer state");

                auto& state =
                    layers_[layer];

                state.device = device;

                state.full_attention =
                    bindings.at(layer).
                        is_full_attention;

                if (state.full_attention) {
                    check(
                        hipMalloc(
                            reinterpret_cast<void**>(
                                &state.k_page),
                            kv_bytes),
                        "allocate persistent K pages");

                    check(
                        hipMalloc(
                            reinterpret_cast<void**>(
                                &state.v_page),
                            kv_bytes),
                        "allocate persistent V pages");

                    check(
                        hipMalloc(
                            reinterpret_cast<void**>(
                                &state.block_table),
                            block_table_bytes),
                        "allocate persistent block table");

                    check(
                        hipMemset(
                            state.k_page,
                            0,
                            kv_bytes),
                        "zero persistent K pages");

                    check(
                        hipMemset(
                            state.v_page,
                            0,
                            kv_bytes),
                        "zero persistent V pages");

                    std::array<
                        std::int32_t,
                        kv_pages>
                        pages{};

                    for (std::size_t page = 0;
                         page < kv_pages;
                         ++page) {

                        pages[page] =
                            static_cast<std::int32_t>(
                                page);
                    }

                    check(
                        hipMemcpy(
                            state.block_table,
                            pages.data(),
                            block_table_bytes,
                            hipMemcpyHostToDevice),
                        "initialize persistent block table");

                    gpu_bytes_[device] +=
                        kv_bytes * 2 +
                        block_table_bytes;
                }
                else {
                    check(
                        hipMalloc(
                            reinterpret_cast<void**>(
                                &state.conv),
                            conv_bytes),
                        "allocate persistent GDN conv");

                    check(
                        hipMalloc(
                            reinterpret_cast<void**>(
                                &state.recurrent),
                            recurrent_bytes),
                        "allocate persistent GDN recurrent");

                    check(
                        hipMemset(
                            state.conv,
                            0,
                            conv_bytes),
                        "zero persistent GDN conv");

                    check(
                        hipMemset(
                            state.recurrent,
                            0,
                            recurrent_bytes),
                        "zero persistent GDN recurrent");

                    gpu_bytes_[device] +=
                        conv_bytes +
                        recurrent_bytes;
                }
            }

            allocated_ = true;
        }
        catch (...) {
            release_noexcept();
            throw;
        }
    }

    void reset()
    {
        if (!allocated_)
            throw std::runtime_error(
                "qwen persistent state is not allocated");

        for (auto& state : layers_) {
            check(
                hipSetDevice(state.device),
                "select persistent state device for reset");

            if (state.full_attention) {
                check(
                    hipMemset(
                        state.k_page,
                        0,
                        kv_bytes),
                    "reset persistent K pages");

                check(
                    hipMemset(
                        state.v_page,
                        0,
                        kv_bytes),
                    "reset persistent V pages");
            }
            else {
                check(
                    hipMemset(
                        state.conv,
                        0,
                        conv_bytes),
                    "reset persistent GDN conv");

                check(
                    hipMemset(
                        state.recurrent,
                        0,
                        recurrent_bytes),
                    "reset persistent GDN recurrent");
            }
        }
    }

    auto& layers()
    {
        return layers_;
    }

    const auto& layers() const
    {
        return layers_;
    }

    std::size_t gpu_bytes(
        int device) const
    {
        if (device < 0 || device > 1)
            throw std::runtime_error(
                "invalid persistent state device");

        return gpu_bytes_[
            static_cast<std::size_t>(
                device)];
    }

private:
    static void check(
        hipError_t error,
        const char* what)
    {
        if (error == hipSuccess)
            return;

        throw std::runtime_error(
            std::string(what) +
            ": " +
            hipGetErrorString(error));
    }

    void release_noexcept() noexcept
    {
        for (auto& state : layers_) {
            if (state.device >= 0)
                (void)hipSetDevice(
                    state.device);

            if (state.k_page)
                (void)hipFree(
                    state.k_page);

            if (state.v_page)
                (void)hipFree(
                    state.v_page);

            if (state.block_table)
                (void)hipFree(
                    state.block_table);

            if (state.conv)
                (void)hipFree(
                    state.conv);

            if (state.recurrent)
                (void)hipFree(
                    state.recurrent);

            state =
                QwenHipPersistentLayerState{};
        }

        gpu_bytes_ = {0, 0};
        allocated_ = false;
    }

    std::array<
        QwenHipPersistentLayerState,
        layer_count>
        layers_{};

    std::array<std::size_t,2>
        gpu_bytes_{};

    bool allocated_ = false;
};

}
