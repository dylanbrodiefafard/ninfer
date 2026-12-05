#pragma once

// The optional DFlash2 companion of a Qwen4-family artifact: the 66 `dflash/` objects at the leaf's
// drafter geometry (config.h kDflash*), as docs/maintainer/qwen3.8-flash-next-artifact.md,
// Section 10, and docs/maintainer/qwen4-35b-a3b-artifact.md, Section 11, define them. Each leaf's
// binder owns its artifact identity and base objects and calls these for the companion.

#include "targets/qwen4/impl/config.h"
#include "targets/qwen4/impl/model_view.h"

#include "artifact/binder.h"

#include <array>
#include <cstdint>
#include <optional>

namespace ninfer::artifact {
class MaterializedArtifact;
}

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// An NVFP4 companion projection [rows,columns] with its checked stored weight divisor.
struct DflashMatrixPlan {
    artifact::ObjectHandle object;
    std::int32_t rows          = 0;
    std::int32_t columns       = 0;
    float weight_scale_divisor = 0.0F;
};

struct DflashLayerPlan {
    artifact::ObjectHandle input_norm;
    DflashMatrixPlan query_key_value;
    artifact::ObjectHandle query_norm;
    artifact::ObjectHandle key_norm;
    DflashMatrixPlan attention_output;
    artifact::ObjectHandle attention_kernel;
    DflashMatrixPlan attention_kernel_projection;
    artifact::ObjectHandle post_attention_norm;
    DflashMatrixPlan gate_up;
    DflashMatrixPlan down;
    artifact::ObjectHandle mlp_kernel;
    DflashMatrixPlan mlp_kernel_projection;
};

struct DflashCompanionPlan {
    DflashMatrixPlan feature_projection;
    artifact::ObjectHandle context_norm;
    std::array<DflashLayerPlan, kDflashLayers> layers;
    artifact::ObjectHandle final_norm;
    DflashMatrixPlan hidden_projection;
    artifact::ObjectHandle predecessor_codebook;
    artifact::ObjectHandle successor_codebook;
};

// Binds the companion for device materialization when the artifact holds `dflash/
// feature_projection`, and returns nothing otherwise. The companion is all or nothing: a missing
// or mismatched companion object, or an NVFP4 weight divisor that is not finite and positive,
// throws artifact::ArtifactError; Binder::finish() rejects companion objects left unbound.
[[nodiscard]] std::optional<DflashCompanionPlan> bind_dflash_companion(artifact::Binder& binder);

// The drafter views of a bound companion, valid as long as `materialized`. Every matrix runs A16
// routes only, so no activation divisor is stored or set. Convolution kernels bind as Tensor
// ne {H,2,2} (hidden fastest) and codebooks as ne {256,vocab rows} (rank fastest): the checkpoint
// bytes, not the rows-first reversal.
[[nodiscard]] DflashWeights
materialize_dflash_companion(const artifact::MaterializedArtifact& materialized,
                             const DflashCompanionPlan& plan);

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
