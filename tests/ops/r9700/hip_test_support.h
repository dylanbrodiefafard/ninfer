#pragma once

// Host-side support shared by the gfx1201 expert-helper Op tests: owning HIP resources, BF16
// conversions and device selection.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::test::r9700 {

inline void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
    }
}

template <class T>
class DeviceArray {
public:
    explicit DeviceArray(std::size_t count) : count_(count) {
        void* pointer = nullptr;
        hip_check(hipMalloc(&pointer, count * sizeof(T)), "hipMalloc");
        data_ = static_cast<T*>(pointer);
    }

    ~DeviceArray() { (void)hipFree(data_); }

    DeviceArray(const DeviceArray&)            = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    [[nodiscard]] T* data() const noexcept { return data_; }

    void upload(const T* host, std::size_t count, std::size_t offset = 0) {
        hip_check(hipMemcpy(data_ + offset, host, count * sizeof(T), hipMemcpyHostToDevice),
                  "upload");
    }

    void upload(const std::vector<T>& host) { upload(host.data(), host.size()); }

    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> host(count_);
        hip_check(hipMemcpy(host.data(), data_, count_ * sizeof(T), hipMemcpyDeviceToHost),
                  "download");
        return host;
    }

    void fill_bytes(int value) {
        hip_check(hipMemset(data_, value, count_ * sizeof(T)), "hipMemset");
    }

private:
    T* data_ = nullptr;
    std::size_t count_;
};

// Host memory registered with HIP and mapped into the device, as the expert-helper mailbox's
// response payload is: data() is the device alias, and the host reads the bytes directly.
template <class T>
class MappedHostArray {
public:
    explicit MappedHostArray(std::size_t count) : count_(count) {
        const std::size_t bytes = (count * sizeof(T) + 4095) / 4096 * 4096;
        host_                   = static_cast<T*>(std::aligned_alloc(4096, bytes));
        if (host_ == nullptr) { throw std::bad_alloc(); }
        try {
            hip_check(hipHostRegister(host_, bytes, hipHostRegisterMapped), "hipHostRegister");
        } catch (...) {
            std::free(host_);
            throw;
        }
        void* alias = nullptr;
        if (hipHostGetDevicePointer(&alias, host_, 0) != hipSuccess) {
            (void)hipHostUnregister(host_);
            std::free(host_);
            throw std::runtime_error("hipHostGetDevicePointer failed");
        }
        alias_ = static_cast<T*>(alias);
    }

    ~MappedHostArray() {
        (void)hipHostUnregister(host_);
        std::free(host_);
    }

    MappedHostArray(const MappedHostArray&)            = delete;
    MappedHostArray& operator=(const MappedHostArray&) = delete;

    [[nodiscard]] T* data() const noexcept { return alias_; }

    [[nodiscard]] T* host() const noexcept { return host_; }

    [[nodiscard]] std::vector<T> download() const { return std::vector<T>(host_, host_ + count_); }

    void fill_bytes(int value) { std::memset(host_, value, count_ * sizeof(T)); }

private:
    T* host_  = nullptr;
    T* alias_ = nullptr;
    std::size_t count_;
};

inline float bf16_round(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    bits          = (bits + 0x7FFFU + ((bits >> 16) & 1U)) & 0xFFFF0000U;
    float rounded = 0.0F;
    std::memcpy(&rounded, &bits, 4);
    return rounded;
}

inline std::uint16_t bf16_bits(float bf16_value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &bf16_value, 4);
    return static_cast<std::uint16_t>(bits >> 16);
}

inline float bf16_value(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16;
    float value              = 0.0F;
    std::memcpy(&value, &word, 4);
    return value;
}

inline float bits_float(std::uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, 4);
    return value;
}

inline int expect_rejected(const std::string& label, const std::function<void()>& call) {
    try {
        call();
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << label << ": invalid call was accepted\n";
    return 1;
}

inline bool select_r9700() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) { return false; }
    for (int device = 0; device < count; ++device) {
        hipDeviceProp_t properties{};
        hip_check(hipGetDeviceProperties(&properties, device), "hipGetDeviceProperties");
        if (std::strncmp(properties.gcnArchName, "gfx1201", 7) == 0) {
            hip_check(hipSetDevice(device), "hipSetDevice");
            return true;
        }
    }
    return false;
}

class Stream {
public:
    Stream() { hip_check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "stream"); }

    ~Stream() { (void)hipStreamDestroy(stream_); }

    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;

    [[nodiscard]] hipStream_t get() const noexcept { return stream_; }

private:
    hipStream_t stream_ = nullptr;
};

} // namespace ninfer::test::r9700
