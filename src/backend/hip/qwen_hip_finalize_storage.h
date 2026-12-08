#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace starlight::backend::hip::qwen {

class QwenHipFinalizeStorage {
public:
    std::uint16_t* final_hidden = nullptr;
    std::uint16_t* logits = nullptr;

    QwenHipFinalizeStorage() = default;

    QwenHipFinalizeStorage(
        const QwenHipFinalizeStorage&) = delete;

    QwenHipFinalizeStorage&
    operator=(
        const QwenHipFinalizeStorage&) = delete;

    QwenHipFinalizeStorage(
        QwenHipFinalizeStorage&&) = delete;

    QwenHipFinalizeStorage&
    operator=(
        QwenHipFinalizeStorage&&) = delete;

    ~QwenHipFinalizeStorage()
    {
        release_noexcept();
    }

    void allocate(
        int device,
        std::size_t hidden,
        std::size_t vocab)
    {
        if (device_ >= 0)
            throw std::runtime_error(
                "qwen finalize storage already allocated");

        device_ = device;

        try {
            check(
                hipSetDevice(device_),
                "select qwen finalize device");

            check(
                hipMalloc(
                    reinterpret_cast<void**>(
                        &final_hidden),
                    hidden *
                        sizeof(std::uint16_t)),
                "allocate qwen final hidden");

            check(
                hipMalloc(
                    reinterpret_cast<void**>(
                        &logits),
                    vocab *
                        sizeof(std::uint16_t)),
                "allocate qwen logits");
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

        free_ptr(final_hidden);
        free_ptr(logits);

        device_ = -1;
    }

    int device_ = -1;
};

}
