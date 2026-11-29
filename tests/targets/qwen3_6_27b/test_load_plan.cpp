#include "artifact/binder.h"
#include "artifact/reader.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"
#include "targets/qwen3_6_27b/impl/variant.h"

#include <ninfer/targets/qwen3_6_27b/package.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using ninfer::artifact::NumericFormat;
using ninfer::targets::qwen3_6_27b::Package;
using namespace ninfer::targets::qwen3_6_27b::detail;

constexpr ninfer::targets::qwen3_6::StartupFeatures kOrdinaryFeatures{
    .vision      = true,
    .speculative = ninfer::SpeculativeBackend::None,
};

bool valid_divisors(const WeightPlan& weight) {
    if (weight.format != NumericFormat::NVFP4) { return false; }
    const float weight_divisor = std::bit_cast<float>(weight.weight_scale_divisor_bits);
    const float input_divisor  = std::bit_cast<float>(weight.input_scale_divisor_bits);
    return std::isfinite(weight_divisor) && weight_divisor > 0.0F && std::isfinite(input_divisor) &&
           input_divisor > 0.0F;
}

int verify_nvfp4(const std::filesystem::path& path) {
    ninfer::artifact::Reader reader(path);
    ninfer::artifact::Binder binder(reader);
    if (Package::resolve_weights(reader.identity(), binder) != WeightsProfile::Nvfp4) {
        std::cerr << "NVFP4 identity resolved to the wrong profile\n";
        return 1;
    }
    const auto plan             = bind_artifact(binder, WeightsProfile::Nvfp4, kOrdinaryFeatures);
    const auto& materialization = plan.materialization;
    const auto base_objects     = std::ranges::count_if(reader.objects(), [](const auto& object) {
        return !ninfer::artifact::object_name(object).starts_with("dflash/");
    });
    const auto placement_name   = [&](const auto& placement) {
        return ninfer::artifact::object_name(binder.descriptor(placement.object));
    };
    const auto is_speculative = [&](const auto& placement) {
        const auto name = placement_name(placement);
        return name.starts_with("dflash/") || name.starts_with("mtp/") ||
               name.starts_with("text/draft_head");
    };
    if (base_objects != 1307 || materialization.object_count != 1373 || !plan.bindings.dflash ||
        materialization.device_objects.size() != 1039 || materialization.host_objects.size() != 6 ||
        materialization.mapped_host_objects.size() != 1 ||
        placement_name(materialization.mapped_host_objects.front()) != "text/token_embedding" ||
        materialization.device_capacity_bytes == 0 ||
        std::ranges::any_of(materialization.device_objects, is_speculative) ||
        std::ranges::none_of(materialization.device_objects, [&](const auto& placement) {
            return placement_name(placement) == "text/output_head";
        })) {
        std::cerr << "unexpected ordinary NVFP4 materialization plan: base=" << base_objects
                  << " total=" << materialization.object_count
                  << " device=" << materialization.device_objects.size()
                  << " host=" << materialization.host_objects.size()
                  << " mapped=" << materialization.mapped_host_objects.size() << '\n';
        return 1;
    }
    if (plan.bindings.token_embedding.format != NumericFormat::W8G32_F16S ||
        plan.bindings.output_head.format != NumericFormat::W8G32_F16S) {
        std::cerr << "NVFP4 vocabulary endpoints have the wrong storage profile\n";
        return 1;
    }

    std::size_t nvfp4_weights          = 0;
    std::size_t bf16_attention_inputs  = 0;
    std::size_t bf16_attention_outputs = 0;
    std::size_t bf16_gdn_outputs       = 0;
    const auto count_weight            = [&](const WeightPlan& weight) {
        if (weight.format == NumericFormat::NVFP4) {
            ++nvfp4_weights;
            return valid_divisors(weight);
        }
        return true;
    };
    for (const TextLayerPlan& layer : plan.bindings.text_layers) {
        if (!count_weight(layer.mlp.gate_up) || !count_weight(layer.mlp.down)) {
            std::cerr << "NVFP4 MLP divisor is invalid\n";
            return 1;
        }
        if (layer.is_full_attention) {
            const WeightPlan& input = layer.attention.query_key_gate_value;
            if (!count_weight(input) || !count_weight(layer.attention.output)) {
                std::cerr << "NVFP4 attention binding is invalid\n";
                return 1;
            }
            bf16_attention_inputs += input.format == NumericFormat::BF16 ? 1 : 0;
            bf16_attention_outputs += layer.attention.output.format == NumericFormat::BF16 ? 1 : 0;
        } else {
            if (!count_weight(layer.gdn.query_key_value_z) || !count_weight(layer.gdn.output)) {
                std::cerr << "NVFP4 GDN binding is invalid\n";
                return 1;
            }
            bf16_gdn_outputs += layer.gdn.output.format == NumericFormat::BF16 ? 1 : 0;
        }
    }
    if (nvfp4_weights != 247 || bf16_attention_inputs != 6 || bf16_attention_outputs != 2 ||
        bf16_gdn_outputs != 1) {
        std::cerr << "NVFP4 Text inventory has the wrong storage profile: nvfp4=" << nvfp4_weights
                  << " bf16_attention_input=" << bf16_attention_inputs
                  << " bf16_attention_output=" << bf16_attention_outputs
                  << " bf16_gdn_output=" << bf16_gdn_outputs << '\n';
        return 1;
    }
    return 0;
}

int verify_rejection(const std::filesystem::path& path) {
    ninfer::artifact::Reader reader(path);
    ninfer::artifact::Binder binder(reader);
    try {
        (void)Package::resolve_weights({"qwen3.8-27b", "unknown"}, binder);
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        if (message.find("qwen3.8-27b/unknown") != std::string::npos) { return 0; }
    }
    std::cerr << "unknown weights identity was not rejected with the full identity\n";
    return 1;
}

int verify_profile_mismatch_rejection() {
    ninfer::DeviceContext device(0);
    ninfer::EngineOptions options;
    options.max_context    = 128;
    options.kv_capacity    = ninfer::KvCapacityPolicy::explicit_capacity(128);
    options.prefill_chunk  = 128;
    options.mixed_forward  = 0;
    options.use_cuda_graph = false;
    auto planner =
        Package::make_sequence_planner(device, options, WeightsProfile::SelectiveFp8Nvfp4);
    const std::uint32_t pages = planner.capacity_curve().minimum_main_page_groups;
    auto sequence             = std::move(planner).finalize(pages);
    RuntimeModelView empty_model;
    try {
        (void)ninfer::targets::qwen3_6::create_program<Variant>(
            empty_model, WeightsProfile::Nvfp4, std::move(sequence), device, nullptr);
    } catch (const std::invalid_argument& error) {
        if (std::string(error.what()).find("weights profile") != std::string::npos) { return 0; }
    }
    std::cerr << "mismatched load/sequence weights profiles were not rejected\n";
    return 1;
}

int verify_selective(const std::filesystem::path& path) {
    ninfer::artifact::Reader reader(path);
    ninfer::artifact::Binder binder(reader);
    if (Package::resolve_weights(reader.identity(), binder) != WeightsProfile::SelectiveFp8Nvfp4) {
        throw std::runtime_error("selective FP8 profile was not identified");
    }
    const auto plan = bind_artifact(binder, WeightsProfile::SelectiveFp8Nvfp4, kOrdinaryFeatures);
    if (plan.bindings.token_embedding.format != NumericFormat::W8G32_F16S ||
        plan.bindings.output_head.format != NumericFormat::W8G32_F16S) {
        throw std::runtime_error("selective FP8 changed vocabulary storage");
    }
    int fp8 = 0;
    for (std::size_t i = 0; i < plan.bindings.text_layers.size(); ++i) {
        const auto& layer = plan.bindings.text_layers[i];
        const auto count  = [&](const WeightPlan& w) {
            if (w.format == NumericFormat::FP8_E4M3FN_ROW_BF16S) ++fp8;
            if (w.format == NumericFormat::NVFP4 && !valid_divisors(w)) {
                throw std::runtime_error("selective profile lost NVFP4 divisor");
            }
        };
        count(layer.mlp.gate_up);
        count(layer.mlp.down);
        if (layer.is_full_attention) {
            const WeightPlan& input = layer.attention.query_key_gate_value;
            count(input);
            count(layer.attention.output);
            if ((i <= 23 && input.format != NumericFormat::BF16) ||
                (i <= 7 && layer.attention.output.format != NumericFormat::BF16)) {
                throw std::runtime_error("selective profile changed protected attention weight");
            }
        } else {
            count(layer.gdn.query_key_value_z);
            count(layer.gdn.output);
            if (i == 4 && layer.gdn.output.format != NumericFormat::BF16) {
                throw std::runtime_error("selective profile changed protected GDN weight");
            }
        }
    }
    if (fp8 == 0) throw std::runtime_error("selective profile contains no FP8 matrices");
    std::cout << "selective FP8 binding verified: " << fp8 << " matrices\n";
    return 0;
}

} // namespace

int main() {
    if (const char* selected = std::getenv("NINFER_SELECTIVE_FP8_WEIGHTS")) {
        return verify_selective(selected);
    }
    const char* artifact = std::getenv("NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: set NINFER_QWEN3_8_27B_NVFP4_DFLASH_WEIGHTS\n";
        return 77;
    }
    if (const int result = verify_rejection(artifact); result != 0) { return result; }
    if (const int result = verify_profile_mismatch_rejection(); result != 0) { return result; }
    if (const int result = verify_nvfp4(artifact); result != 0) { return result; }
    return 0;
}
