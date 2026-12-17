#include "ninfer/targets/deepseek_v4_1_flash/checkpoint.h"

#include "artifact/reader.h"

#include <array>
#include <optional>
#include <string>

namespace ninfer::targets::deepseek_v4_1_flash {

Checkpoint artifact_checkpoint(const artifact::Reader& reader) {
    const std::array<artifact::TensorContentSelection, 1> selection{{
        {"text/output_norm", std::nullopt},
    }};
    const std::string identity = reader.tensor_content_identity(selection);
    if (identity ==
        "tensor-sha256-v1:106d923ec10eacd33ab35b4c7cc49feca6b3393ec2d1915ae1008ee999c813cf") {
        return Checkpoint::V1017;
    }
    if (identity ==
        "tensor-sha256-v1:c4fee5b978b28fc40f4ab0011a6e65beb293bff966838c32dcf9728575888cd6") {
        return Checkpoint::V1214;
    }
    throw artifact::ArtifactError("unrecognized DeepSeek checkpoint provenance in " +
                                  reader.path().string() + ": text/output_norm is " + identity);
}

std::string_view checkpoint_name(Checkpoint checkpoint) noexcept {
    return checkpoint == Checkpoint::V1214 ? "1214" : "1017";
}

std::string_view engram_source_sha256(Checkpoint checkpoint) noexcept {
    return checkpoint == Checkpoint::V1214
               ? "3cdd2f60798e829eb1c826ed78ce6b93b8406de0c12e3ac6b3649706b673bbe8"
               : "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3";
}

} // namespace ninfer::targets::deepseek_v4_1_flash
