"""The `qwen4-35b-a3b/nvfp4-fp8` object inventory and its source mapping.

`docs/maintainer/qwen4-35b-a3b-artifact.md` is the authority for every name, shape, format, row
order, and source transform defined here. The FP8 matrices and the NVFP4 routed experts are
quantized from the BF16 checkpoint by one of two conversion modes (`Quantization`): `rtn` encodes
them directly (FP8 row round-to-nearest, stored-scale MSE NVFP4) and `gptq` copies the S2
quantization study's GPTQ payloads, except the attention input's query and key rows, which are
round-to-nearest in both modes. Every other tensor is an exact copy of its BF16 checkpoint words.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from tools.artifact.container import ResourceSpec, TensorSpec

MODEL_ID = "qwen4-35b-a3b"
WEIGHTS_ID = "nvfp4-fp8"

HIDDEN = 2048
LAYERS = 40
VOCAB = 248320
EXPERTS = 256
INTERMEDIATE = 512
MATRICES = ("gate", "up", "down")
QSA_LAYERS = frozenset(range(3, LAYERS, 4))
PLE_LAYER = 1
HC_FLAT = 4 * HIDDEN
HC_RANK = 256
GDN_KEY = 2048
GDN_VALUE = 4096
GDN_HEADS = 32
GDN_CONV_CHANNELS = 2 * GDN_KEY + GDN_VALUE
QSA_HEADS = 16
QSA_HEAD_DIM = 256
QSA_KV = 512
QSA_QUERY = QSA_HEADS * QSA_HEAD_DIM
INDEX_QUERY = 512
INDEX_KEY = 128
MOE_CONTROL_ROWS = 288
NGRAM_HEADS = 16

# Artifact resource name -> checkpoint file. The checkpoint ships its Hugging Face tokenizer and
# Jinja chat template for ecosystems without its Python chat encoding in `tokenizer-compat/`.
FRONTEND_RESOURCES = {
    "tokenizer.json": "tokenizer-compat/tokenizer.json",
    "tokenizer_config.json": "tokenizer-compat/tokenizer_config.json",
    "chat_template.jinja": "tokenizer-compat/chat_template.jinja",
    "generation_config.json": "generation_config.json",
    "preprocessor_config.json": "preprocessor_config.json",
    "video_preprocessor_config.json": "video_preprocessor_config.json",
}

BF16 = "BF16"
FP32 = "FP32"
I32 = "I32"
FP8 = "FP8_E4M3FN_ROW_BF16S"
E2M1 = "E2M1G16_E4M3FN"
_LAYOUTS = {
    BF16: "contiguous-le-v1",
    FP32: "contiguous-le-v1",
    I32: "contiguous-le-v1",
    FP8: "row-scale-v1",
    E2M1: "moe-expert-tiles-v1",
}


class Quantization(enum.Enum):
    """Conversion mode of the FP8 matrices and the routed experts (contract, Section 3.2)."""

    RTN = "rtn"  # calibration-free: FP8 row round-to-nearest, stored-scale MSE NVFP4
    GPTQ = "gptq"  # the S2 study's GPTQ payloads; attention q/k rows round-to-nearest


class Family(enum.Enum):
    """Byte-accounting family of an object."""

    FRONTEND = "frontend"
    VOCABULARY = "vocabulary"
    HYPER_CONNECTION = "hyper_connection"
    PLE = "ple"
    GDN_INPUT = "gdn_input"
    GDN_OUTPUT = "gdn_output"
    GDN_CONTROL = "gdn_control"
    ATTENTION_INPUT = "attention_input"
    ATTENTION_OUTPUT = "attention_output"
    ATTENTION_CONTROL = "attention_control"
    MOE_CONTROL = "moe_control"
    SHARED_EXPERT = "shared_expert"
    ROUTED_EXPERTS = "routed_experts"
    ROUTED_EXPERT_TABLES = "routed_expert_tables"


class Transform(enum.Enum):
    """Closed set of source-to-object transforms (exact word moves unless stated)."""

    ROWS = "rows"  # concatenate the parts' rows in order
    QSA_QUERY_KEY_GATE_VALUE = "qsa_query_key_gate_value"  # de-interleave q_proj per head
    INDEX_QUERY = "index_query"  # rows [0, 512) of index_qk_proj
    INDEX_KEY = "index_key"  # rows [512, 640) of index_qk_proj
    MOE_CONTROL = "moe_control"  # router rows, shared-expert gate row, zero rows
    CONV_TAP_MAJOR = "conv_tap_major"  # [C,1,4] -> [4,C]
    CONV_TAPS_FASTEST = "conv_taps_fastest"  # [C,1,4] -> [C,4]
    WIDEN_FP32 = "widen_fp32"  # exact BF16 -> FP32
    INT64_WORDS = "int64_words"  # int64 [n] -> I32 [n,2] (low word, high word)
    RESOURCE = "resource"
    ROUTED_RECORDS = "routed_records"  # NVFP4 expert words -> moe-expert-tiles-v1 records
    ROUTED_SCALES = "routed_scales"  # expert matrix multipliers -> [layers, experts, 3]
    FP8_ROWS = "fp8_rows"  # FP8 rows of the reference tensors, concatenated in order
    # FP8 q/k/v rows (q and k always round-to-nearest), de-interleaved into [q, k, gate, v].
    FP8_ATTENTION_INPUT = "fp8_attention_input"


FP8_TRANSFORMS = frozenset((Transform.FP8_ROWS, Transform.FP8_ATTENTION_INPUT))
ROUTED_TRANSFORMS = frozenset((Transform.ROUTED_RECORDS, Transform.ROUTED_SCALES))


@dataclass(frozen=True, slots=True)
class ObjectPlan:
    """One stored object: its spec, its source names, and how they become its words.

    ``sources`` are checkpoint tensor names, frontend file names (relative to the checkpoint), or,
    for an FP8 object, the study record keys `{layer}:{hf_key}` of `gptq` mode (`final` and `head`
    for the final hyper-connection and the head). An FP8 object also names the BF16 checkpoint
    tensors it quantizes (``reference``, combined by ``reference_transform``): `rtn` mode encodes
    them, `gptq` mode encodes the attention input's q and k references, and the validator reports
    every FP8 object's error against them.
    """

    spec: TensorSpec | ResourceSpec
    family: Family
    transform: Transform
    sources: tuple[str, ...]
    reference: tuple[str, ...] = ()
    reference_transform: Transform | None = None


def _tensor(
    name: str,
    shape: tuple[int, ...],
    numeric_format: str,
    family: Family,
    transform: Transform,
    *sources: str,
) -> ObjectPlan:
    return ObjectPlan(
        TensorSpec(name, shape, numeric_format, _LAYOUTS[numeric_format]),
        family,
        transform,
        sources,
    )


def _fp8(
    name: str,
    shape: tuple[int, int],
    family: Family,
    layer: int | str,
    checkpoint_prefix: str,
    keys: tuple[str, ...],
) -> ObjectPlan:
    """An FP8 parent quantized from the checkpoint rows of `keys`, rows concatenated in order."""

    return ObjectPlan(
        TensorSpec(name, shape, FP8, _LAYOUTS[FP8]),
        family,
        Transform.FP8_ROWS,
        tuple(f"{layer}:{key}" for key in keys),
        tuple(checkpoint_prefix + key for key in keys),
        Transform.ROWS,
    )


def _hyper_connection(prefix: str, source: str, layer: int | str, module: str) -> list[ObjectPlan]:
    """One hyper-connection read: BF16 norm (and write for a block), FP8 down and up."""

    checkpoint = source + module
    plans = [
        _tensor(
            prefix + "/norm",
            (HC_FLAT,),
            BF16,
            Family.HYPER_CONNECTION,
            Transform.ROWS,
            checkpoint + "hc_norm.weight",
        ),
        _fp8(
            prefix + "/down",
            (HC_RANK, HC_FLAT),
            Family.HYPER_CONNECTION,
            layer,
            source,
            (module + "input_mix_weight_down.weight",),
        ),
        _fp8(
            prefix + "/up",
            (HC_FLAT, HC_RANK),
            Family.HYPER_CONNECTION,
            layer,
            source,
            (module + "input_mix_weight_up.weight",),
        ),
    ]
    if layer != "final":
        plans.append(
            _tensor(
                prefix + "/write",
                (4, HC_FLAT),
                BF16,
                Family.HYPER_CONNECTION,
                Transform.ROWS,
                checkpoint + "block_inject_weight.weight",
            )
        )
    return plans


def _ple(prefix: str, source: str) -> list[ObjectPlan]:
    embedding = source + "ple_embedding."
    plans = [
        _tensor(
            prefix + "/key_projection",
            (HC_FLAT, HIDDEN),
            BF16,
            Family.PLE,
            Transform.ROWS,
            source + "key_proj.weight",
        ),
        _tensor(
            prefix + "/value_projection",
            (HIDDEN, HIDDEN),
            BF16,
            Family.PLE,
            Transform.ROWS,
            source + "value_proj.weight",
        ),
    ]
    plans += [
        _tensor(
            f"{prefix}/{role}_norm",
            (HC_FLAT,),
            BF16,
            Family.PLE,
            Transform.ROWS,
            f"{source}norm_{role}.weight",
        )
        for role in ("key", "query", "conv")
    ]
    plans.append(
        _tensor(
            prefix + "/convolution",
            (HC_FLAT, 4),
            BF16,
            Family.PLE,
            Transform.CONV_TAPS_FASTEST,
            source + "conv1d.weight",
        )
    )
    plans += [
        _tensor(
            f"{prefix}/{name}",
            (rows, 2),
            I32,
            Family.PLE,
            Transform.INT64_WORDS,
            embedding + key,
        )
        for name, rows, key in (
            ("ngram_hash_multipliers", 3, "layer_multipliers"),
            ("ngram_head_offsets", NGRAM_HEADS, "ngram_heads_offsets"),
            ("ngram_head_sizes", NGRAM_HEADS, "ngram_heads_vocab_sizes"),
        )
    ]
    return plans


def _gdn(prefix: str, source: str, layer: int) -> list[ObjectPlan]:
    linear = source + "linear_attn."
    control = Family.GDN_CONTROL
    return [
        _fp8(
            prefix + "/query_key_value_z",
            (2 * GDN_KEY + 2 * GDN_VALUE, HIDDEN),
            Family.GDN_INPUT,
            layer,
            source,
            ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"),
        ),
        _tensor(
            prefix + "/convolution",
            (4, GDN_CONV_CHANNELS),
            BF16,
            control,
            Transform.CONV_TAP_MAJOR,
            linear + "conv1d.weight",
        ),
        _tensor(
            prefix + "/a_b_projection",
            (2 * GDN_HEADS, HIDDEN),
            BF16,
            control,
            Transform.ROWS,
            linear + "in_proj_a.weight",
            linear + "in_proj_b.weight",
        ),
        _tensor(
            prefix + "/a_log", (GDN_HEADS,), FP32, control, Transform.WIDEN_FP32, linear + "A_log"
        ),
        _tensor(
            prefix + "/dt_bias",
            (GDN_HEADS,),
            FP32,
            control,
            Transform.WIDEN_FP32,
            linear + "dt_bias",
        ),
        _tensor(prefix + "/norm", (128,), BF16, control, Transform.ROWS, linear + "norm.weight"),
        _fp8(
            prefix + "/output",
            (HIDDEN, GDN_VALUE),
            Family.GDN_OUTPUT,
            layer,
            source,
            ("linear_attn.out_proj.weight",),
        ),
    ]


QK_KEYS = ("self_attn.q_proj.weight", "self_attn.k_proj.weight")
V_KEY = "self_attn.v_proj.weight"


def _attention(prefix: str, source: str, layer: int) -> list[ObjectPlan]:
    attention = source + "self_attn."
    control = Family.ATTENTION_CONTROL
    return [
        ObjectPlan(
            TensorSpec(
                prefix + "/query_key_gate_value",
                (2 * QSA_QUERY + 2 * QSA_KV, HIDDEN),
                FP8,
                _LAYOUTS[FP8],
            ),
            Family.ATTENTION_INPUT,
            Transform.FP8_ATTENTION_INPUT,
            (f"{layer}:{V_KEY}",),
            tuple(source + key for key in (*QK_KEYS, V_KEY)),
            Transform.QSA_QUERY_KEY_GATE_VALUE,
        ),
        _tensor(
            prefix + "/query_norm",
            (QSA_HEAD_DIM,),
            BF16,
            control,
            Transform.ROWS,
            attention + "q_norm.weight",
        ),
        _tensor(
            prefix + "/key_norm",
            (QSA_HEAD_DIM,),
            BF16,
            control,
            Transform.ROWS,
            attention + "k_norm.weight",
        ),
        _tensor(
            prefix + "/index_query",
            (INDEX_QUERY, HIDDEN),
            BF16,
            control,
            Transform.INDEX_QUERY,
            attention + "indexer.index_qk_proj.weight",
        ),
        _tensor(
            prefix + "/index_key",
            (INDEX_KEY, HIDDEN),
            BF16,
            control,
            Transform.INDEX_KEY,
            attention + "indexer.index_qk_proj.weight",
        ),
        _tensor(
            prefix + "/index_query_norm",
            (INDEX_KEY,),
            BF16,
            control,
            Transform.ROWS,
            attention + "indexer.q_layernorm.weight",
        ),
        _tensor(
            prefix + "/index_key_norm",
            (INDEX_KEY,),
            BF16,
            control,
            Transform.ROWS,
            attention + "indexer.k_layernorm.weight",
        ),
        _fp8(
            prefix + "/output",
            (HIDDEN, QSA_QUERY),
            Family.ATTENTION_OUTPUT,
            layer,
            source,
            ("self_attn.o_proj.weight",),
        ),
    ]


def _moe(prefix: str, source: str, layer: int) -> list[ObjectPlan]:
    mlp = source + "mlp."
    plans = [
        _tensor(
            prefix + "/control",
            (MOE_CONTROL_ROWS, HIDDEN),
            BF16,
            Family.MOE_CONTROL,
            Transform.MOE_CONTROL,
            mlp + "gate.weight",
            mlp + "shared_expert_gate.weight",
        )
    ]
    for matrix in MATRICES:
        shape = (HIDDEN, INTERMEDIATE) if matrix == "down" else (INTERMEDIATE, HIDDEN)
        plans.append(
            _fp8(
                f"{prefix}/shared_{matrix}",
                shape,
                Family.SHARED_EXPERT,
                layer,
                source,
                (f"mlp.shared_expert.{matrix}_proj.weight",),
            )
        )
    return plans


ROUTED_PREFIX = "text/routed_experts"
ROUTED_RECORDS = ROUTED_PREFIX + "/records"
MATRIX_SCALES = ROUTED_PREFIX + "/matrix_scales"


def build_inventory(frontend_bytes: dict[str, int]) -> tuple[ObjectPlan, ...]:
    """Return the complete ordered inventory; `frontend_bytes` maps resource names to sizes."""

    plans: list[ObjectPlan] = [
        ObjectPlan(
            ResourceSpec("frontend/" + name, "raw-bytes-v1", frontend_bytes[name]),
            Family.FRONTEND,
            Transform.RESOURCE,
            (path,),
        )
        for name, path in FRONTEND_RESOURCES.items()
    ]
    text = "model.language_model."
    plans.append(
        _tensor(
            "text/token_embedding",
            (VOCAB, HIDDEN),
            BF16,
            Family.VOCABULARY,
            Transform.ROWS,
            text + "embed_tokens.weight",
        )
    )
    for layer in range(LAYERS):
        prefix = f"text/layers/{layer}"
        source = f"{text}layers.{layer}."
        if layer == PLE_LAYER:
            plans.extend(_ple(prefix + "/ple", source + "ple."))
        plans.extend(
            _hyper_connection(
                prefix + "/mixer_hyper_connection", source, layer, "attn_hyper_connection."
            )
        )
        if layer in QSA_LAYERS:
            plans.extend(_attention(prefix + "/attention", source, layer))
        else:
            plans.extend(_gdn(prefix + "/gdn", source, layer))
        plans.extend(
            _hyper_connection(
                prefix + "/moe_hyper_connection", source, layer, "mlp_hyper_connection."
            )
        )
        plans.extend(_moe(prefix + "/moe", source, layer))
    plans.extend(
        _hyper_connection("text/final_hyper_connection", text, "final", "hyper_connection_mixer.")
    )
    plans.append(
        ObjectPlan(
            TensorSpec("text/output_head", (VOCAB, HIDDEN), FP8, _LAYOUTS[FP8]),
            Family.VOCABULARY,
            Transform.FP8_ROWS,
            ("head:lm_head",),
            ("lm_head.weight",),
            Transform.ROWS,
        )
    )
    plans.append(
        _tensor(
            ROUTED_RECORDS,
            (LAYERS * EXPERTS, HIDDEN, INTERMEDIATE),
            E2M1,
            Family.ROUTED_EXPERTS,
            Transform.ROUTED_RECORDS,
        )
    )
    plans.append(
        _tensor(
            MATRIX_SCALES,
            (LAYERS, EXPERTS, len(MATRICES)),
            FP32,
            Family.ROUTED_EXPERT_TABLES,
            Transform.ROUTED_SCALES,
        )
    )
    return tuple(plans)
