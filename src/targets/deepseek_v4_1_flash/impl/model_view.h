#pragma once

// Non-owning views of a bound deepseek-v4.1-flash/gsq-rco-coder model
// (docs/maintainer/deepseek-v4.1-flash-artifact.md Sections 5 and 6). Every tensor is device
// memory except the token embedding, which is device-mapped pinned host memory. The routed-expert
// records are not part of the view: the Program places them (runtime/expert_placement.h).

#include "targets/deepseek_v4_1_flash/impl/config.h"

#include "core/tensor.h"
#include "ninfer/ops/iq_expert_record.h"

#include <array>
#include <optional>

namespace ninfer::targets::deepseek_v4_1_flash {

// One hyper-connection mixing head: fn FP32 ne {20480, 24}, scale FP32 [3], base FP32 [24].
struct MhcWeights {
    Tensor fn;
    Tensor scale;
    Tensor base;
};

// A KV source layer's compressor and index-key projection. kv and gate are BF16 ne {5120, 512}
// (gate empty at ratio 1), norm FP32 [512], index_key BF16 ne {512, 128}, index_key_norm FP32
// [128].
struct CompressorWeights {
    Tensor kv;
    Tensor gate;
    Tensor norm;
    Tensor index_key;
    Tensor index_key_norm;
};

// An index layer's query and head-weight projections: query_b BF16 ne {1280, 4096},
// head_weights BF16 ne {5120, 32}.
struct IndexerWeights {
    Tensor query_b;
    Tensor head_weights;
};

// An Engram layer's projection (GGML_Q5_K [25600, 6144]) and folded gate (FP32 ne {5120, 4}).
struct EngramWeights {
    Weight kv;
    Tensor gate;
};

struct LayerWeights {
    Tensor attention_norm; // FP32 [5120]
    MhcWeights hc_attention;
    MhcWeights hc_ffn;
    Weight q_a;                   // W8G32_F16S [1280, 5120]
    Tensor q_a_norm;              // FP32 [1280]
    Weight q_b;                   // GGML_Q5_K [32768, 1280]
    Weight kv;                    // W8G32_F16S [512, 5120]
    Tensor kv_norm;               // FP32 [512]
    Tensor sinks;                 // FP32 [64]
    CompressorWeights compressor; // KV source layers only
    IndexerWeights indexer;       // index layers only
    Weight output_a;              // GGML_Q5_K [8192, 4096]: 8 groups of [1024, 4096]
    Weight output_b;              // GGML_Q5_K [5120, 8192]
    EngramWeights engram;         // Engram layers only
    Tensor ffn_norm;              // FP32 [5120]
    Tensor router_gate;           // BF16 ne {5120, 192}
    Tensor router_bias;           // FP32 [192]
    Weight shared_gate;           // GGML_Q5_K [2304, 5120]
    Weight shared_up;             // GGML_Q5_K [2304, 5120]
    Weight shared_down;           // GGML_Q5_K [5120, 2304]
    ops::IqExpertCodecPair expert_codecs;
};

// One DSpark stage (a V4.1 block with window-only attention at theta 10000): every matrix
// W8G32_F16S, the router BF16 ne {5120, 64} over the kept experts with its FP32 bias [64]. The
// routed experts are placed with the target's (runtime/expert_placement.h).
struct DsparkStageWeights {
    Tensor attention_norm; // FP32 [5120]
    MhcWeights hc_attention;
    MhcWeights hc_ffn;
    Weight q_a;         // [1280, 5120]
    Tensor q_a_norm;    // FP32 [1280]
    Weight q_b;         // [32768, 1280]
    Weight kv;          // [512, 5120]
    Tensor kv_norm;     // FP32 [512]
    Tensor sinks;       // FP32 [64]
    Weight output_a;    // [8192, 4096]: 8 groups of [1024, 4096]
    Weight output_b;    // [5120, 8192]
    Tensor ffn_norm;    // FP32 [5120]
    Tensor router_gate; // BF16 ne {5120, 64}
    Tensor router_bias; // FP32 [64]
    Weight shared_gate; // [2304, 5120]
    Weight shared_up;   // [2304, 5120]
    Weight shared_down; // [5120, 2304]
};

struct DsparkWeights {
    Weight main_proj; // W8G32_F16S [5120, 15360]
    Tensor main_norm; // FP32 [5120]
    std::array<DsparkStageWeights, kDsparkStages> stages;
    Tensor norm;         // FP32 [5120], the head read's norm
    Tensor markov_embed; // BF16 ne {256, 129280}
    Tensor markov_head;  // BF16 ne {256, 129280}
    Tensor confidence;   // FP32 [5376]
};

struct ModelView {
    Weight embedding;   // GGML_Q5_K or BF16 [129280, 5120], mapped host
    Tensor output_norm; // FP32 [5120]
    Weight head;        // GGML_Q5_K [129280, 5120]
    std::array<LayerWeights, kLayers> layers;
    // Present when the artifact carries the dspark/ companion.
    std::optional<DsparkWeights> dspark;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
