#pragma once

#include "core/hip_device.h"

#include <dlfcn.h>

#include <cstdlib>
#include <exception>
#include <sstream>

namespace ninfer::runtime::expert_offload {

// Only the qualification fixture opts in. ROCTx ranges identify the exact API submissions;
// asynchronous GPU activity must still be joined by the profiler's correlation IDs.
class PrefillProfiler {
public:
    static bool enabled() { return std::getenv("NINFER_QUAL_ROCTX") != nullptr; }

    static const PrefillProfiler& get() {
        static const PrefillProfiler profiler;
        return profiler;
    }

    PrefillProfiler() : library_(dlopen("librocprofiler-sdk-roctx.so.1", RTLD_NOW | RTLD_LOCAL)) {
        if (library_ == nullptr) { throw HipError("prefill trace cannot open ROCTx"); }
        push_   = reinterpret_cast<Push>(dlsym(library_, "roctxRangePushA"));
        pop_    = reinterpret_cast<Pop>(dlsym(library_, "roctxRangePop"));
        resume_ = reinterpret_cast<Control>(dlsym(library_, "roctxProfilerResume"));
        pause_  = reinterpret_cast<Control>(dlsym(library_, "roctxProfilerPause"));
        if (push_ == nullptr || pop_ == nullptr || resume_ == nullptr || pause_ == nullptr) {
            close();
            throw HipError("prefill trace cannot resolve ROCTx ranges");
        }
    }

    ~PrefillProfiler() { close(); }

    PrefillProfiler(const PrefillProfiler&)            = delete;
    PrefillProfiler& operator=(const PrefillProfiler&) = delete;

    template <typename F>
    void selected(F&& fn) const {
        if (resume_(0) != 0) { throw HipError("prefill ROCTx resume failed"); }
        try {
            fn();
        } catch (...) {
            if (pause_(0) != 0) { std::terminate(); }
            throw;
        }
        if (pause_(0) != 0) { throw HipError("prefill ROCTx pause failed"); }
    }

    template <typename F>
    void range(const HipStream& stream, std::uint64_t ticket, const char* label, F&& fn) const {
        std::ostringstream name;
        name << "ninfer-dma:" << std::hex << reinterpret_cast<std::uintptr_t>(stream.get()) << ':'
             << std::dec << ticket << ':' << label;
        if (push_(name.str().c_str()) < 0) { throw HipError("prefill ROCTx range push failed"); }
        try {
            fn();
        } catch (...) {
            if (pop_() < 0) { std::terminate(); }
            throw;
        }
        if (pop_() < 0) { throw HipError("prefill ROCTx range pop failed"); }
    }

private:
    void close() const noexcept {
        if (dlclose(library_) != 0) { std::terminate(); }
    }

    using Push    = int (*)(const char*);
    using Pop     = int (*)();
    using Control = int (*)(std::uint64_t);
    void* const library_;
    Push push_      = nullptr;
    Pop pop_        = nullptr;
    Control resume_ = nullptr;
    Control pause_  = nullptr;
};

} // namespace ninfer::runtime::expert_offload
