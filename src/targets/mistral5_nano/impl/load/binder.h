#pragma once

// Loads a mistral5-nano .ninfer artifact (docs/maintainer/mistral5-nano-artifact.md) into the
// storage behind a ModelView.

#include "targets/mistral5/impl/model_view.h"

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"

#include <ninfer/targets/qwen3_6/frontend_resources.h>

#include <string>
#include <string_view>

namespace ninfer::targets::mistral5_nano {

// The checkpoint identity the binder accepts. The weights id names the one storage contract,
// which fixes every object's format (artifact doc, Section 3).
inline constexpr std::string_view kModelId   = "mistral5-nano";
inline constexpr std::string_view kWeightsId = "mxfp4-mxfp8";

/**
 * The resident model: every dense tensor in device memory (materialized from the artifact) except
 * the BF16 token embedding, which stays in device-mapped pinned host memory, and, with
 * OutputHeadPlacement::File, the BF16 output head, which stays in the artifact (ModelView::head is
 * then null). The object keeps the output head's file location either way. The routed-expert
 * records are not loaded: the object keeps their file location, and the expert residency reads
 * each record into the VRAM slot its placement gives it. Every MoE block's matrix_scales view one
 * device FP32 [E,3] buffer of 1.0 this object owns. The tekken.json frontend resource is retained
 * as the shared frontend's Mistral resources.
 *
 * Construction reads from an opened artifact (the caller owns the Reader, which must live through
 * the load), accepts only mistral5-nano/mxfp4-mxfp8, binds every artifact object by its
 * documented name, format, layout and shape, and throws artifact::ArtifactError for another
 * identity or a missing, extra or mismatched object, or a record range that is not 4096-aligned;
 * it propagates I/O, allocation and CUDA failures. The views stay valid while the object lives;
 * it is not movable because ModelView points into its storage.
 */
class LoadedModel {
public:
    LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                artifact::LoadProgress* progress = nullptr,
                OutputHeadPlacement output_head  = OutputHeadPlacement::Device);

    LoadedModel(const LoadedModel&)            = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;

    [[nodiscard]] const ModelView& view() const noexcept { return view_; }

    [[nodiscard]] const ExpertRecordFile& expert_records() const noexcept { return records_; }

    [[nodiscard]] const OutputHeadFile& output_head_file() const noexcept { return head_file_; }

    [[nodiscard]] const qwen3_6::MistralFrontendResources& frontend_resources() const noexcept {
        return frontend_;
    }

    [[nodiscard]] const artifact::MaterializationStats& materialization_stats() const noexcept {
        return dense_.stats();
    }

private:
    artifact::MaterializedArtifact dense_;
    DeviceBuffer matrix_scales_;
    ExpertRecordFile records_;
    OutputHeadFile head_file_;
    qwen3_6::MistralFrontendResources frontend_;
    ModelView view_{};
};

} // namespace ninfer::targets::mistral5_nano
