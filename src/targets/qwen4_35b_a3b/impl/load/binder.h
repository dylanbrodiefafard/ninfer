#pragma once

// Loads a qwen4-35b-a3b .ninfer artifact (docs/maintainer/qwen4-35b-a3b-artifact.md) into the
// storage behind a ModelView.

#include "targets/qwen4/impl/model_view.h"
#include "targets/qwen4/impl/ngram_table.h"
#include "targets/qwen4/impl/load/expert_record_source.h"
#include "targets/qwen4/impl/runtime/expert_residency.h"

#include "artifact/materializer.h"
#include "core/arena.h"
#include "core/device.h"
#include <ninfer/targets/qwen3_6/frontend_resources.h>

#include <memory>
#include <mutex>
#include <string_view>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::targets::qwen4_35b_a3b {

// The checkpoint identity the binder accepts. The weights id names the one storage contract,
// which fixes every object's format (artifact doc, Section 3.1).
inline constexpr std::string_view kModelId   = "qwen4-35b-a3b";
inline constexpr std::string_view kWeightsId = "nvfp4-fp8";

/**
 * The resident model: every dense tensor in device memory (materialized from the artifact) except
 * the BF16 token embedding, which stays in device-mapped pinned host memory. The routed-expert
 * records are not loaded: the object keeps their file location (ExpertRecordSource, every record
 * NVFP4G16), and the Program streams each record to the destination its placement gives it (VRAM
 * slots or a pinned host store). A Program that keeps every record on the host shares the one full
 * store this object fills on first use. Each layer's shared expert is three device-resident FP8
 * row-scaled matrices; their shared_matrix_scales [1,1,1] live in one device buffer this object
 * owns. The six frontend resources are retained as host bytes for the shared Qwen3.6 frontend.
 * When the artifact carries the optional DFlash2 companion (`dflash/`), every one of its 66 objects
 * is device-resident in the same dense materialization and ModelView::dflash views it; without
 * the companion ModelView::dflash is empty.
 *
 * Construction reads from an opened artifact (the caller owns identity dispatch and the Reader,
 * which must live through the dense load), accepts only qwen4-35b-a3b/nvfp4-fp8, binds every
 * artifact object by its documented name, format, layout and shape (each fixed by the profile),
 * and throws artifact::ArtifactError for another identity, a missing, extra or mismatched object
 * (a partial companion included), routed gate and up multipliers that differ, or a companion
 * matrix whose stored weight divisor is not finite and positive; it propagates I/O, allocation
 * and CUDA failures.
 * A non-null `progress` receives the materializer's "weights" phase from the constructing thread
 * in Synchronous mode and from the streaming thread in Overlapped mode. In Overlapped mode, only
 * tensor metadata and host resources are usable until finish_dense_load(); destruction waits for
 * streaming. The views stay valid while the object lives; it is not movable because ModelView
 * points into its storage.
 */
class LoadedModel {
public:
    enum class DenseLoad { Synchronous, Overlapped };
    LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                artifact::LoadProgress* progress = nullptr,
                DenseLoad load                   = DenseLoad::Synchronous);

    // Required before reading the dense tensor contents when using Overlapped.
    void finish_dense_load() const;

    LoadedModel(const LoadedModel&)            = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;

    [[nodiscard]] const ModelView& view() const noexcept { return view_; }

    // The n-gram hash constants the checkpoint stores; the n-gram table must carry the same ones.
    [[nodiscard]] const NgramHashConstants& ngram_constants() const noexcept { return ngram_; }

    [[nodiscard]] const ExpertRecordSource& expert_records() const noexcept { return *experts_; }

    /**
     * The pinned host store holding every routed-expert record, filled from the artifact by the
     * first call (a full direct-I/O pass over the records; `progress`, if non-null, receives the
     * "experts" phase from the calling thread) and shared by every later call. Thread-safe; a
     * failed fill leaves nothing behind and the next call retries. The store lives as long as
     * this object. Throws artifact::ArtifactError when the pass misses a record, and propagates
     * I/O and allocation failures.
     */
    [[nodiscard]] const ExpertHostStore&
    full_expert_store(const artifact::LoadProgress* progress = nullptr) const;

    [[nodiscard]] const qwen3_6::FrontendResources& frontend_resources() const noexcept {
        return frontend_;
    }

    // File, upload and staging counters of the dense materialization (the routed records excluded).
    [[nodiscard]] const artifact::MaterializationStats& materialization_stats() const noexcept {
        return dense_.stats();
    }

private:
    artifact::MaterializedArtifact dense_;
    // FP32 [3] of 1.0: every layer's shared_matrix_scales (the FP8 row multipliers carry the
    // shared expert's whole scale).
    DeviceBuffer shared_matrix_scales_;
    std::unique_ptr<ExpertRecordSource> experts_;
    mutable std::once_flag full_store_once_;
    mutable std::unique_ptr<ExpertHostStore> full_store_;
    ModelView view_{};
    NgramHashConstants ngram_;
    qwen3_6::FrontendResources frontend_;
};

} // namespace ninfer::targets::qwen4_35b_a3b
