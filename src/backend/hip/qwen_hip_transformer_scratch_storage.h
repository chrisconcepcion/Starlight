#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace starlight::backend::hip::qwen {

class QwenHipGdnScratchStorage {
public:
    std::uint16_t* h = nullptr;

    float* g = nullptr;
    float* beta = nullptr;

    std::uint16_t* q = nullptr;
    std::uint16_t* k = nullptr;
    std::uint16_t* v = nullptr;
    std::uint16_t* z = nullptr;

    std::uint16_t* recurrent_output = nullptr;
    std::uint16_t* normalized_output = nullptr;

    std::uint16_t* h_post = nullptr;
    std::uint16_t* mlp = nullptr;

    std::uint16_t* conv_states = nullptr;
    float* recurrent_states = nullptr;

    std::int32_t* valid = nullptr;
    std::int32_t* initial = nullptr;
    std::int32_t* snapshot = nullptr;

    void* workspace = nullptr;

    QwenHipGdnScratchStorage() = default;

    QwenHipGdnScratchStorage(
        const QwenHipGdnScratchStorage&) = delete;

    QwenHipGdnScratchStorage&
    operator=(
        const QwenHipGdnScratchStorage&) = delete;

    QwenHipGdnScratchStorage(
        QwenHipGdnScratchStorage&&) = delete;

    QwenHipGdnScratchStorage&
    operator=(
        QwenHipGdnScratchStorage&&) = delete;

    ~QwenHipGdnScratchStorage()
    {
        release_noexcept();
    }

    void allocate(
        int device,
        std::size_t hidden,
        std::size_t heads,
        std::size_t q_heads,
        std::size_t state_dim,
        std::size_t value_heads,
        std::size_t mlp_rows,
        std::size_t conv_channels,
        std::size_t slots,
        std::size_t workspace_bytes = 1 << 20)
    {
        if (device_ >= 0)
            throw std::runtime_error(
                "qwen GDN scratch already allocated");

        device_ = device;

        try {
            check(
                hipSetDevice(device_),
                "select qwen GDN scratch device");

            alloc(
                reinterpret_cast<void**>(&h),
                hidden * sizeof(std::uint16_t),
                "allocate qwen GDN h");

            alloc(
                reinterpret_cast<void**>(&g),
                heads * sizeof(float),
                "allocate qwen GDN g");

            alloc(
                reinterpret_cast<void**>(&beta),
                heads * sizeof(float),
                "allocate qwen GDN beta");

            alloc(
                reinterpret_cast<void**>(&q),
                q_heads * state_dim *
                    sizeof(std::uint16_t),
                "allocate qwen GDN q");

            alloc(
                reinterpret_cast<void**>(&k),
                q_heads * state_dim *
                    sizeof(std::uint16_t),
                "allocate qwen GDN k");

            alloc(
                reinterpret_cast<void**>(&v),
                value_heads * state_dim *
                    sizeof(std::uint16_t),
                "allocate qwen GDN v");

            alloc(
                reinterpret_cast<void**>(&z),
                value_heads * state_dim *
                    sizeof(std::uint16_t),
                "allocate qwen GDN z");

            alloc(
                reinterpret_cast<void**>(
                    &recurrent_output),
                value_heads * state_dim *
                    sizeof(std::uint16_t),
                "allocate qwen GDN recurrent output");

            alloc(
                reinterpret_cast<void**>(
                    &normalized_output),
                value_heads * state_dim *
                    sizeof(std::uint16_t),
                "allocate qwen GDN normalized output");

            alloc(
                reinterpret_cast<void**>(&h_post),
                hidden * sizeof(std::uint16_t),
                "allocate qwen GDN post hidden");

            alloc(
                reinterpret_cast<void**>(&mlp),
                mlp_rows * sizeof(std::uint16_t),
                "allocate qwen GDN mlp");

            const std::size_t conv_bytes =
                conv_channels * 3 * slots *
                sizeof(std::uint16_t);

            const std::size_t recurrent_bytes =
                state_dim * state_dim *
                value_heads * slots *
                sizeof(float);

            alloc(
                reinterpret_cast<void**>(
                    &conv_states),
                conv_bytes,
                "allocate qwen GDN conv states");

            alloc(
                reinterpret_cast<void**>(
                    &recurrent_states),
                recurrent_bytes,
                "allocate qwen GDN recurrent states");

            alloc(
                reinterpret_cast<void**>(&valid),
                sizeof(std::int32_t),
                "allocate qwen GDN valid");

            alloc(
                reinterpret_cast<void**>(&initial),
                sizeof(std::int32_t),
                "allocate qwen GDN initial");

            alloc(
                reinterpret_cast<void**>(&snapshot),
                sizeof(std::int32_t),
                "allocate qwen GDN snapshot");

            alloc(
                &workspace,
                workspace_bytes,
                "allocate qwen GDN workspace");

            check(
                hipMemset(
                    conv_states,
                    0,
                    conv_bytes),
                "zero qwen GDN conv states");

            check(
                hipMemset(
                    recurrent_states,
                    0,
                    recurrent_bytes),
                "zero qwen GDN recurrent states");

            const std::int32_t valid_value = 1;
            const std::int32_t initial_value = 0;
            const std::int32_t snapshot_value = 1;

            check(
                hipMemcpy(
                    valid,
                    &valid_value,
                    sizeof(valid_value),
                    hipMemcpyHostToDevice),
                "initialize qwen GDN valid");

            check(
                hipMemcpy(
                    initial,
                    &initial_value,
                    sizeof(initial_value),
                    hipMemcpyHostToDevice),
                "initialize qwen GDN initial");

            check(
                hipMemcpy(
                    snapshot,
                    &snapshot_value,
                    sizeof(snapshot_value),
                    hipMemcpyHostToDevice),
                "initialize qwen GDN snapshot");
        }
        catch (...) {
            release_noexcept();
            throw;
        }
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

    static void alloc(
        void** ptr,
        std::size_t bytes,
        const char* what)
    {
        check(
            hipMalloc(ptr, bytes),
            what);
    }

    void release_noexcept() noexcept
    {
        if (device_ >= 0)
            (void)hipSetDevice(device_);

        free_ptr(h);
        free_ptr(g);
        free_ptr(beta);

        free_ptr(q);
        free_ptr(k);
        free_ptr(v);
        free_ptr(z);

        free_ptr(recurrent_output);
        free_ptr(normalized_output);

        free_ptr(h_post);
        free_ptr(mlp);

        free_ptr(conv_states);
        free_ptr(recurrent_states);

        free_ptr(valid);
        free_ptr(initial);
        free_ptr(snapshot);

        free_ptr(workspace);

        device_ = -1;
    }

    template <class T>
    static void free_ptr(
        T*& ptr) noexcept
    {
        if (ptr)
            (void)hipFree(ptr);

        ptr = nullptr;
    }

    int device_ = -1;
};


class QwenHipAttentionScratchStorage {
public:
    std::uint16_t* h = nullptr;

    std::uint16_t* q = nullptr;
    std::uint16_t* gate = nullptr;
    std::uint16_t* k = nullptr;
    std::uint16_t* v = nullptr;

    std::uint16_t* q_normed = nullptr;
    std::uint16_t* k_normed = nullptr;

    std::uint16_t* attention = nullptr;

    std::uint16_t* h_post = nullptr;
    std::uint16_t* mlp = nullptr;

    std::uint16_t* k_page = nullptr;
    std::uint16_t* v_page = nullptr;

    std::int32_t* position = nullptr;
    std::int32_t* table_row = nullptr;
    std::int32_t* block_table = nullptr;

    QwenHipAttentionScratchStorage() = default;

    QwenHipAttentionScratchStorage(
        const QwenHipAttentionScratchStorage&) = delete;

    QwenHipAttentionScratchStorage&
    operator=(
        const QwenHipAttentionScratchStorage&) = delete;

    QwenHipAttentionScratchStorage(
        QwenHipAttentionScratchStorage&&) = delete;

    QwenHipAttentionScratchStorage&
    operator=(
        QwenHipAttentionScratchStorage&&) = delete;

    ~QwenHipAttentionScratchStorage()
    {
        release_noexcept();
    }

    void allocate(
        int device,
        std::size_t hidden,
        std::size_t attention_rows,
        std::size_t kv_rows,
        std::size_t mlp_rows,
        std::size_t head_dim,
        std::size_t page_size,
        std::size_t kv_heads)
    {
        if (device_ >= 0)
            throw std::runtime_error(
                "qwen attention scratch already allocated");

        device_ = device;

        try {
            check(
                hipSetDevice(device_),
                "select qwen attention scratch device");

            alloc(
                reinterpret_cast<void**>(&h),
                hidden * sizeof(std::uint16_t),
                "allocate qwen attention h");

            alloc(
                reinterpret_cast<void**>(&q),
                attention_rows * sizeof(std::uint16_t),
                "allocate qwen attention q");

            alloc(
                reinterpret_cast<void**>(&gate),
                attention_rows * sizeof(std::uint16_t),
                "allocate qwen attention gate");

            alloc(
                reinterpret_cast<void**>(&k),
                kv_rows * sizeof(std::uint16_t),
                "allocate qwen attention k");

            alloc(
                reinterpret_cast<void**>(&v),
                kv_rows * sizeof(std::uint16_t),
                "allocate qwen attention v");

            alloc(
                reinterpret_cast<void**>(&q_normed),
                attention_rows * sizeof(std::uint16_t),
                "allocate qwen attention q normed");

            alloc(
                reinterpret_cast<void**>(&k_normed),
                kv_rows * sizeof(std::uint16_t),
                "allocate qwen attention k normed");

            alloc(
                reinterpret_cast<void**>(&attention),
                attention_rows * sizeof(std::uint16_t),
                "allocate qwen attention result");

            alloc(
                reinterpret_cast<void**>(&h_post),
                hidden * sizeof(std::uint16_t),
                "allocate qwen attention post hidden");

            alloc(
                reinterpret_cast<void**>(&mlp),
                mlp_rows * sizeof(std::uint16_t),
                "allocate qwen attention mlp");

            const std::size_t page_bytes =
                head_dim *
                page_size *
                kv_heads *
                sizeof(std::uint16_t);

            alloc(
                reinterpret_cast<void**>(&k_page),
                page_bytes,
                "allocate qwen attention K page");

            alloc(
                reinterpret_cast<void**>(&v_page),
                page_bytes,
                "allocate qwen attention V page");

            alloc(
                reinterpret_cast<void**>(&position),
                sizeof(std::int32_t),
                "allocate qwen attention position");

            alloc(
                reinterpret_cast<void**>(&table_row),
                sizeof(std::int32_t),
                "allocate qwen attention table row");

            alloc(
                reinterpret_cast<void**>(&block_table),
                sizeof(std::int32_t),
                "allocate qwen attention block table");

            check(
                hipMemset(
                    k_page,
                    0,
                    page_bytes),
                "zero qwen attention K page");

            check(
                hipMemset(
                    v_page,
                    0,
                    page_bytes),
                "zero qwen attention V page");

            const std::int32_t zero = 0;

            check(
                hipMemcpy(
                    position,
                    &zero,
                    sizeof(zero),
                    hipMemcpyHostToDevice),
                "initialize qwen attention position");

            check(
                hipMemcpy(
                    table_row,
                    &zero,
                    sizeof(zero),
                    hipMemcpyHostToDevice),
                "initialize qwen attention table row");

            check(
                hipMemcpy(
                    block_table,
                    &zero,
                    sizeof(zero),
                    hipMemcpyHostToDevice),
                "initialize qwen attention block table");
        }
        catch (...) {
            release_noexcept();
            throw;
        }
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

    static void alloc(
        void** ptr,
        std::size_t bytes,
        const char* what)
    {
        check(
            hipMalloc(ptr, bytes),
            what);
    }

    template <class T>
    static void free_ptr(
        T*& ptr) noexcept
    {
        if (ptr)
            (void)hipFree(ptr);

        ptr = nullptr;
    }

    void release_noexcept() noexcept
    {
        if (device_ >= 0)
            (void)hipSetDevice(device_);

        free_ptr(h);

        free_ptr(q);
        free_ptr(gate);
        free_ptr(k);
        free_ptr(v);

        free_ptr(q_normed);
        free_ptr(k_normed);

        free_ptr(attention);

        free_ptr(h_post);
        free_ptr(mlp);

        free_ptr(k_page);
        free_ptr(v_page);

        free_ptr(position);
        free_ptr(table_row);
        free_ptr(block_table);

        device_ = -1;
    }

    int device_ = -1;
};

}
