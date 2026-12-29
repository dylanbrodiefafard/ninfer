// The expert helper refuses to start unless HSA_USE_SVM=0 and HSA_USERPTR_FOR_PAGED_MEM=0 are set
// (core/hip_device.h, require_hip_driver_memory), and it does so before its first CUDA or HIP call:
// the driver reads the settings when it opens, and this test runs without a GPU. The options name a
// PCI address that no device has, so a helper that got past the check could not start either.
#include "targets/mistral5/impl/runtime/expert_helper.h"

#include "core/hip_device.h"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer::targets::mistral5_nano;

constexpr const char* kSvm  = "HSA_USE_SVM";
constexpr const char* kPage = "HSA_USERPTR_FOR_PAGED_MEM";

void set(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
}

// Expects a refusal that names `missing`, the first setting that is not "0".
int refuses(const char* svm, const char* page, const char* missing) {
    set(kSvm, svm);
    set(kPage, page);
    const std::vector<float> scales(static_cast<std::size_t>(kTrunkRecords) * 3, 1.0F);
    const std::string name = std::string(kSvm) + "=" + (svm == nullptr ? "(unset)" : svm) + " " +
                             kPage + "=" + (page == nullptr ? "(unset)" : page);
    try {
        const ExpertHelper helper({.pci            = "ffff:ff:1f.7",
                                   .round_tokens   = {1},
                                   .prefill_tokens = 4096,
                                   .matrix_scales  = scales},
                                  nullptr);
    } catch (const ninfer::HipError& error) {
        if (std::string(error.what()).find(std::string(missing) + "=0") != std::string::npos) {
            return 0;
        }
        std::cerr << "FAIL " << name << ": " << error.what() << '\n';
        return 1;
    }
    std::cerr << "FAIL " << name << ": the helper started\n";
    return 1;
}

} // namespace

int main() {
    try {
        int failures = 0;
        failures += refuses(nullptr, nullptr, kSvm);
        failures += refuses("0", nullptr, kPage);
        failures += refuses(nullptr, "0", kSvm);
        failures += refuses("1", "0", kSvm);
        failures += refuses("0", "1", kPage);
        failures += refuses("0", "", kPage);
        failures += refuses("00", "0", kSvm);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mistral5 expert helper start\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "mistral5 expert helper start: " << error.what() << '\n';
        return 1;
    }
}
