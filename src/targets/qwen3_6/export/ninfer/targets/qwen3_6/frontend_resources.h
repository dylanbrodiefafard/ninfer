#pragma once

#include "artifact/binder.h"

#include <ninfer/targets/qwen3_6/frontend.h>

#include <string>

namespace ninfer::artifact {
class MaterializedArtifact;
}

namespace ninfer::targets::qwen3_6 {

struct FrontendResourcePlan {
    artifact::ObjectHandle tokenizer_json;
    artifact::ObjectHandle tokenizer_config_json;
    artifact::ObjectHandle chat_template_jinja;
    artifact::ObjectHandle generation_config_json;
    artifact::ObjectHandle preprocessor_config_json;
    artifact::ObjectHandle video_preprocessor_config_json;
};

struct FrontendResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
    std::string preprocessor_config_json;
    std::string video_preprocessor_config_json;
};

// The Mistral v15 dialect's single resource, the checkpoint's Tekken tokenizer.
struct MistralFrontendResourcePlan {
    artifact::ObjectHandle tekken_json;
};

struct MistralFrontendResources {
    std::string tekken_json;
};

[[nodiscard]] FrontendResourcePlan bind_frontend_resources(artifact::Binder& binder);
[[nodiscard]] MistralFrontendResourcePlan bind_mistral_frontend_resources(artifact::Binder& binder);
[[nodiscard]] FrontendResources
take_frontend_resources(artifact::MaterializedArtifact& materialized,
                        const FrontendResourcePlan& plan);
[[nodiscard]] MistralFrontendResources
take_mistral_frontend_resources(artifact::MaterializedArtifact& materialized,
                                const MistralFrontendResourcePlan& plan);

} // namespace ninfer::targets::qwen3_6
