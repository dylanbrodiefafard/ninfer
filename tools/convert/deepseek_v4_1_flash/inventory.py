"""The closed source and artifact inventories of `deepseek-v4.1-flash/gsq-rco-coder`.

`expected_gguf_tensors()` is every tensor the six Coder shards must hold, with its ggml type and
`ne`; `check_metadata()` requires every model hyperparameter to equal this identity's
compile-time value and rejects unknown keys; `build_plan()` maps the accepted source onto the
`.ninfer` objects of `docs/maintainer/deepseek-v4.1-flash-artifact.md`. Nothing read from the
GGUF configures the plan: a value that differs is an error.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np

from tools.artifact.container import ResourceSpec, TensorSpec

MODEL_ID = "deepseek-v4.1-flash"
WEIGHTS_ID = "gsq-rco-coder"

LAYERS = 40
HIDDEN = 5120
INTERMEDIATE = 2304
EXPERTS = 192
VOCAB = 129_280
MERGES = 127_741
HEADS = 64
HEAD_DIM = 512
Q_RANK = 1280
OUTPUT_GROUPS = 8
OUTPUT_RANK = 1024
HC = 4
HC_MIX = (2 + HC) * HC  # 24 hyper-connection mixing outputs: pre 4, post 4, residual 16
INDEXER_HEADS = 32
INDEXER_DIM = 128
ENGRAM_LAYERS = (1, 14)
ENGRAM_HEADS = 24  # (n-gram orders 2..4) x 8 heads per Engram layer
ENGRAM_ROW = 256
ENGRAM_ROWS = 768_022_850
ENGRAM_MODULE_ROWS = (384_006_168, 384_016_682)
COMPRESSED_VOCAB = 99_092
COMPRESSOR_LAYERS = (2, 8, 14, 20)
COMPRESSOR_GATE_LAYERS = (2, 8, 14)
INDEXER_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)

# Routed gate/up and down codecs per layer ([FMT] §1.4).
_GATE_UP_IQ1_M = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 16, 20, 21, 30}
_GATE_UP_IQ2_XS = {17, 19, 27, 34, 35, 38, 39}
_DOWN_IQ2_XXS = {7, 8, 10, 18, 22, 25, 28, 38}
_DOWN_IQ2_XS = {23, 26, 33, 39}


def gate_up_codec(layer: int) -> str:
    if layer in _GATE_UP_IQ1_M:
        return "IQ1_M"
    return "IQ2_XS" if layer in _GATE_UP_IQ2_XS else "IQ2_XXS"


def down_codec(layer: int) -> str:
    if layer in _DOWN_IQ2_XXS:
        return "IQ2_XXS"
    return "IQ2_XS" if layer in _DOWN_IQ2_XS else "IQ1_M"


# Special token ids and strings the frontend compiles in (plan §2.4).
SPECIAL_TOKENS = {
    0: "<｜begin▁of▁sentence｜>",
    1: "<｜end▁of▁sentence｜>",
    128799: "<｜System｜>",
    128803: "<｜User｜>",
    128804: "<｜Assistant｜>",
    128821: "<think>",
    128822: "</think>",
    128825: "｜DSML｜",
    128828: "<｜latest_reminder｜>",
}


def expected_gguf_tensors() -> dict[str, tuple[str, tuple[int, ...]]]:
    """Name -> (ggml type, ne) of the 1,043 tensors of the six shards ([FMT] §1.2)."""
    out: dict[str, tuple[str, tuple[int, ...]]] = {
        "token_embd.weight": ("Q5_K", (HIDDEN, VOCAB)),
        "output.weight": ("Q5_K", (HIDDEN, VOCAB)),
        "output_norm.weight": ("F32", (HIDDEN,)),
        "per_layer_token_embd.weight": ("IQ4_NL", (ENGRAM_ROW, ENGRAM_ROWS)),
    }
    for layer in range(LAYERS):
        p = f"blk.{layer}."
        out |= {
            p + "ffn_gate_exps.weight": (gate_up_codec(layer), (HIDDEN, INTERMEDIATE, EXPERTS)),
            p + "ffn_up_exps.weight": (gate_up_codec(layer), (HIDDEN, INTERMEDIATE, EXPERTS)),
            p + "ffn_down_exps.weight": (down_codec(layer), (INTERMEDIATE, HIDDEN, EXPERTS)),
            p + "ffn_gate_shexp.weight": ("Q5_K", (HIDDEN, INTERMEDIATE)),
            p + "ffn_up_shexp.weight": ("Q5_K", (HIDDEN, INTERMEDIATE)),
            p + "ffn_down_shexp.weight": ("Q5_K", (INTERMEDIATE, HIDDEN)),
            p + "ffn_gate_inp.weight": ("BF16", (HIDDEN, EXPERTS)),
            p + "exp_probs_b.bias": ("F32", (EXPERTS,)),
            p + "exp_probs_b_vl.bias": ("F32", (EXPERTS,)),
            p + "attn_q_a.weight": ("Q8_0", (HIDDEN, Q_RANK)),
            p + "attn_q_b.weight": ("Q5_K", (Q_RANK, HEADS * HEAD_DIM)),
            p + "attn_kv.weight": ("Q8_0", (HIDDEN, HEAD_DIM)),
            p + "attn_output_a.weight": (
                "Q5_K",
                (HEADS * HEAD_DIM // OUTPUT_GROUPS, OUTPUT_GROUPS * OUTPUT_RANK),
            ),
            p + "attn_output_b.weight": ("Q5_K", (OUTPUT_GROUPS * OUTPUT_RANK, HIDDEN)),
            p + "attn_sinks.weight": ("F32", (HEADS,)),
            p + "attn_norm.weight": ("F32", (HIDDEN,)),
            p + "ffn_norm.weight": ("F32", (HIDDEN,)),
            p + "attn_q_a_norm.weight": ("F32", (Q_RANK,)),
            p + "attn_kv_a_norm.weight": ("F32", (HEAD_DIM,)),
        }
        for site in ("attn", "ffn"):
            out |= {
                p + f"hc_{site}_fn.weight": ("F32", (HC * HIDDEN, HC_MIX)),
                p + f"hc_{site}_base.weight": ("F32", (HC_MIX,)),
                p + f"hc_{site}_scale.weight": ("F32", (3,)),
            }
        if layer in COMPRESSOR_LAYERS:
            out |= {
                p + "attn_compressor_kv.weight": ("BF16", (HIDDEN, HEAD_DIM)),
                p + "attn_compressor_norm.weight": ("F32", (HEAD_DIM,)),
                p + "indexer.attn_k.weight": ("BF16", (HEAD_DIM, INDEXER_DIM)),
                p + "indexer.k_norm.weight": ("F32", (INDEXER_DIM,)),
            }
        if layer in COMPRESSOR_GATE_LAYERS:
            out[p + "attn_compressor_gate.weight"] = ("BF16", (HIDDEN, HEAD_DIM))
        if layer in INDEXER_LAYERS:
            out |= {
                p + "indexer.attn_q_b.weight": ("BF16", (Q_RANK, INDEXER_HEADS * INDEXER_DIM)),
                p + "indexer.proj.weight": ("BF16", (HIDDEN, INDEXER_HEADS)),
            }
        if layer in ENGRAM_LAYERS:
            out |= {
                p + "engram_kv.weight": ("Q5_K", (ENGRAM_HEADS * ENGRAM_ROW, (HC + 1) * HIDDEN)),
                p + "engram_gate.weight": ("F32", (HIDDEN, HC)),
            }
    return out


# Source tensors accounted for but not ingested in v1: the image-token router bias (Vision is
# deferred) and the Engram table, which the tier file carries.
EXCLUDED_TENSORS = frozenset(
    {f"blk.{layer}.exp_probs_b_vl.bias" for layer in range(LAYERS)}
    | {"per_layer_token_embd.weight"}
)


def _f32(value: float) -> float:
    return float(np.float32(value))


_COMPRESS_RATIOS = [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]

# Hyperparameters that must equal this identity's compiled values.
EXPECTED_METADATA: dict[str, object] = {
    "general.architecture": "deepseek41",
    "general.type": "model",
    "general.file_type": 19,
    "general.quantization_version": 2,
    "deepseek41.block_count": LAYERS,
    "deepseek41.context_length": 1_048_576,
    "deepseek41.embedding_length": HIDDEN,
    "deepseek41.attention.head_count": HEADS,
    "deepseek41.attention.head_count_kv": 1,
    "deepseek41.rope.scaling.type": "yarn",
    "deepseek41.rope.scaling.factor": 16.0,
    "deepseek41.rope.scaling.original_context_length": 65_536,
    "deepseek41.rope.scaling.yarn_beta_fast": 32.0,
    "deepseek41.rope.scaling.yarn_beta_slow": 1.0,
    "deepseek41.rope.freq_base": 10_000.0,
    "deepseek41.attention.layer_norm_rms_epsilon": _f32(1e-20),
    "deepseek41.expert_count": EXPERTS,
    "deepseek41.expert_used_count": 6,
    "deepseek41.expert_gating_func": 4,
    "deepseek41.attention.key_length": HEAD_DIM,
    "deepseek41.attention.value_length": HEAD_DIM,
    "deepseek41.rope.dimension_count": 64,
    "deepseek41.attention.q_lora_rank": Q_RANK,
    "deepseek41.attention.sliding_window": 128,
    "deepseek41.expert_feed_forward_length": INTERMEDIATE,
    "deepseek41.expert_shared_count": 1,
    "deepseek41.expert_weights_scale": 1.5,
    "deepseek41.expert_weights_norm": True,
    "deepseek41.swiglu_clamp_exp": [10.0] * LAYERS,
    "deepseek41.swiglu_clamp_shexp": [10.0] * LAYERS,
    "deepseek41.attention.indexer.head_count": INDEXER_HEADS,
    "deepseek41.attention.indexer.key_length": INDEXER_DIM,
    "deepseek41.attention.indexer.top_k": 512,
    "deepseek41.attention.output_group_count": OUTPUT_GROUPS,
    "deepseek41.attention.output_lora_rank": OUTPUT_RANK,
    "deepseek41.attention.compress_ratios": _COMPRESS_RATIOS,
    "deepseek41.attention.compress_rope_freq_base": 160_000.0,
    "deepseek41.hyper_connection.count": HC,
    "deepseek41.hyper_connection.sinkhorn_iterations": 20,
    "deepseek41.hyper_connection.epsilon": _f32(1e-6),
    "deepseek41.hash_layer_count": 0,
    "deepseek41.attention.kv_source_layers": list(COMPRESSOR_LAYERS),
    "deepseek41.attention.indexer.source_layers": list(INDEXER_LAYERS),
    "deepseek41.attention.indexer.candidate_source_layer": 20,
    "deepseek41.attention.indexer.candidate_top_k_blocks": 2048,
    "deepseek41.attention.indexer.candidate_block_size": 8,
    "deepseek41.ple.layers": list(ENGRAM_LAYERS),
    "deepseek41.ple.ngram_size": 4,
    "deepseek41.ple.heads_per_ngram": 8,
    "deepseek41.embedding_length_per_layer_input": ENGRAM_ROW,
    "deepseek41.engram.pad_token_id": 2,
    "tokenizer.ggml.model": "gpt2",
    "tokenizer.ggml.pre": "joyai-llm",
    "tokenizer.ggml.bos_token_id": 0,
    "tokenizer.ggml.eos_token_id": 1,
    "tokenizer.ggml.padding_token_id": 1,
    "tokenizer.ggml.add_bos_token": False,
    "tokenizer.ggml.add_eos_token": False,
    "split.count": 6,
    "split.tensors.count": 1043,
}

# Data arrays validated structurally and stored in the artifact.
DATA_METADATA = frozenset(
    {
        "deepseek41.ple.layer_multipliers",
        "deepseek41.ple.head_offsets",
        "deepseek41.ple.head_vocab_sizes",
        "deepseek41.engram.token_map",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
    }
)

# Descriptive keys with no model meaning (names, licence, imatrix counts, the GGUF's Jinja chat
# template, which `encoding.py` supersedes, and shard bookkeeping).
DESCRIPTIVE_METADATA = frozenset(
    {
        "general.size_label",
        "general.name",
        "general.basename",
        "general.license",
        "general.quantized_by",
        "general.tags",
        "general.description",
        "quantize.imatrix.entries_count",
        "quantize.imatrix.chunks_count",
        "tokenizer.chat_template",
        "deepseek41.engram.source",
        "split.no",
    }
)


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24 (the first 13 prime bases)."""
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    if n < 2:
        return False
    if n in bases:
        return True
    if any(n % p == 0 for p in bases):
        return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _equal(actual: object, expected: object) -> bool:
    if isinstance(expected, list):
        values = np.asarray(actual).tolist() if isinstance(actual, np.ndarray) else actual
        return (
            isinstance(values, list)
            and len(values) == len(expected)
            and all(_equal(a, e) for a, e in zip(values, expected, strict=True))
        )
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is bool and actual is expected
    if isinstance(expected, float):
        return isinstance(actual, (int, float)) and float(actual) == expected
    return type(actual) is type(expected) and actual == expected


@dataclass(frozen=True, slots=True)
class EngramData:
    """The Engram hash constants (exact integers) and the frontend vocabulary."""

    token_map: np.ndarray  # [VOCAB] int32
    multipliers: np.ndarray  # [2, 4] int64
    head_sizes: np.ndarray  # [2, 24] int64 (primes)
    head_offsets: np.ndarray  # [2, 24] int64 (absolute rows of the concatenated table)


def check_metadata(shard_metadata: list[dict]) -> EngramData:
    """Validate every metadata key of every shard; return the stored data arrays."""
    for index, metadata in enumerate(shard_metadata):
        for key, value in metadata.items():
            if key in EXPECTED_METADATA or key in DESCRIPTIVE_METADATA:
                if key in EXPECTED_METADATA and not _equal(value, EXPECTED_METADATA[key]):
                    raise ValueError(f"shard {index + 1}: {key} = {value!r} is not this identity's")
            elif key in DATA_METADATA:
                if index != 0:
                    raise ValueError(f"shard {index + 1}: data key {key} outside shard 1")
            else:
                raise ValueError(f"shard {index + 1}: unknown metadata key {key}")
    first = shard_metadata[0]
    missing = [k for k in (*EXPECTED_METADATA, *DATA_METADATA) if k not in first]
    if missing:
        raise ValueError("shard 1 lacks " + ", ".join(sorted(missing)[:6]))

    tokens, merges = first["tokenizer.ggml.tokens"], first["tokenizer.ggml.merges"]
    types = np.asarray(first["tokenizer.ggml.token_type"])
    if len(tokens) != VOCAB or len(merges) != MERGES or types.shape != (VOCAB,):
        raise ValueError("tokenizer vocabulary, merge or token-type counts differ")
    if len(set(tokens)) != VOCAB or not set(types.tolist()) <= {1, 3, 4}:
        raise ValueError("tokenizer tokens are not distinct or token types are not 1, 3, 4")
    for token_id, text in SPECIAL_TOKENS.items():
        if tokens[token_id] != text or types[token_id] not in (3, 4):
            raise ValueError(f"special token {token_id} is not {text!r}")

    token_map = np.asarray(first["deepseek41.engram.token_map"])
    if token_map.dtype != np.int32 or token_map.shape != (VOCAB,):
        raise ValueError("engram.token_map must be int32 [129280]")
    if token_map.min() != 0 or token_map.max() != COMPRESSED_VOCAB - 1:
        raise ValueError("engram.token_map does not span the compressed vocabulary")
    multipliers = np.asarray(first["deepseek41.ple.layer_multipliers"])
    sizes = np.asarray(first["deepseek41.ple.head_vocab_sizes"])
    offsets = np.asarray(first["deepseek41.ple.head_offsets"])
    if multipliers.shape != (8,) or sizes.shape != (48,) or offsets.shape != (48,):
        raise ValueError("Engram multiplier, size or offset counts differ")
    bound = (2**63 - 1) // COMPRESSED_VOCAB
    if any(int(m) % 2 == 0 or not 0 < int(m) <= bound for m in multipliers):
        raise ValueError("Engram multipliers must be odd and bound the hash products below 2^63")
    if not all(_is_prime(int(size)) for size in sizes):
        raise ValueError("Engram head sizes must be primes")
    prefix = np.concatenate(([0], np.cumsum(sizes.astype(np.int64))[:-1]))
    if not np.array_equal(offsets.astype(np.int64), prefix) or int(sizes.sum()) != ENGRAM_ROWS:
        raise ValueError("Engram head offsets are not the prefix sums of the head sizes")
    module_rows = sizes.astype(np.int64).reshape(2, ENGRAM_HEADS).sum(axis=1)
    if tuple(int(v) for v in module_rows) != ENGRAM_MODULE_ROWS:
        raise ValueError("Engram module row counts differ")
    return EngramData(
        token_map=token_map.astype(np.int32),
        multipliers=multipliers.astype(np.int64).reshape(2, 4),
        head_sizes=sizes.astype(np.int64).reshape(2, ENGRAM_HEADS),
        head_offsets=offsets.astype(np.int64).reshape(2, ENGRAM_HEADS),
    )


def check_tensors(tensors: dict, *, external_engram: bool = False) -> None:
    """Validate the Coder inventory, excluding the Engram table for text-only input."""
    expected = expected_gguf_tensors()
    if external_engram:
        del expected["per_layer_token_embd.weight"]
    unknown = sorted(set(tensors) - set(expected))
    missing = sorted(set(expected) - set(tensors))
    if unknown or missing:
        raise ValueError(f"tensor inventory differs: unknown {unknown[:4]}, missing {missing[:4]}")
    for name, (type_name, ne) in expected.items():
        tensor = tensors[name]
        if tensor.type_name != type_name or tensor.ne != ne:
            raise ValueError(f"{name}: {tensor.type_name} {tensor.ne}, expected {type_name} {ne}")


# --- Artifact objects ---------------------------------------------------------------------------


class Transform(enum.Enum):
    VOCABULARY = "frontend vocabulary JSON from the tokenizer metadata"
    DIRECT = "direct BF16/F32 words copied unchanged"
    Q8_0_TO_W8 = "Q8_0 blocks split into W8G32_F16S codes and scales"
    Q5K_ROWS = "Q5_K super-blocks copied unchanged"
    IQ_GATE_UP = "gate and up rows interleaved by 8 into iq-lane-tiles-v1 planes"
    IQ_DOWN = "down rows into iq-lane-tiles-v1 planes"
    TOKEN_MAP = "engram.token_map as I32"
    INT64_WORDS = "int64 Engram constants as little-endian I32 word pairs"
    KEPT_EXPERTS = "kept-experts JSON as I32"


@dataclass(frozen=True, slots=True)
class ObjectPlan:
    spec: TensorSpec | ResourceSpec
    transform: Transform
    sources: tuple[str, ...]


VOCABULARY_RESOURCE = "frontend/bpe_vocabulary.json"
TOKEN_MAP = "text/engram/token_map"
HASH_MULTIPLIERS = "text/engram/hash_multipliers"
HEAD_SIZES = "text/engram/head_sizes"
HEAD_OFFSETS = "text/engram/head_offsets"
KEPT_EXPERTS = "text/routed_experts/kept_experts"
# The tensors whose `tensor-sha256-v1` content identity binds an Engram tier file to an artifact.
ENGRAM_BINDING_TENSORS = (HASH_MULTIPLIERS, HEAD_OFFSETS, HEAD_SIZES, TOKEN_MAP)

_LAYOUT = {
    "BF16": "contiguous-le-v1",
    "FP32": "contiguous-le-v1",
    "I32": "contiguous-le-v1",
    "W8G32_F16S": "row-split-k128-v1",
    "GGML_Q5_K": "ggml-block-rows-v1",
    "GGML_IQ1_M": "iq-lane-tiles-v1",
    "GGML_IQ2_XXS": "iq-lane-tiles-v1",
    "GGML_IQ2_XS": "iq-lane-tiles-v1",
}
_DIRECT = {"F32": "FP32", "BF16": "BF16"}


def _tensor(name: str, shape: tuple[int, ...], fmt: str, transform: Transform, *sources: str):
    return ObjectPlan(TensorSpec(name, shape, fmt, _LAYOUT[fmt]), transform, sources)


def _source_shape(ne: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(reversed(ne))


def build_plan(vocabulary_bytes: int) -> tuple[ObjectPlan, ...]:
    """Every artifact object in payload order: frontend, root tensors, then layer by layer."""
    sources = expected_gguf_tensors()

    def direct(name: str, source: str) -> ObjectPlan:
        type_name, ne = sources[source]
        return _tensor(name, _source_shape(ne), _DIRECT[type_name], Transform.DIRECT, source)

    def q5k(name: str, source: str, shape: tuple[int, ...] | None = None) -> ObjectPlan:
        shape = shape or _source_shape(sources[source][1])
        return _tensor(name, shape, "GGML_Q5_K", Transform.Q5K_ROWS, source)

    def w8(name: str, source: str) -> ObjectPlan:
        return _tensor(
            name, _source_shape(sources[source][1]), "W8G32_F16S", Transform.Q8_0_TO_W8, source
        )

    plans = [
        ObjectPlan(
            ResourceSpec(VOCABULARY_RESOURCE, "raw-bytes-v1", vocabulary_bytes),
            Transform.VOCABULARY,
            (),
        ),
        q5k("text/token_embedding", "token_embd.weight"),
        direct("text/output_norm", "output_norm.weight"),
        q5k("text/head", "output.weight"),
        _tensor(TOKEN_MAP, (VOCAB,), "I32", Transform.TOKEN_MAP),
        _tensor(
            HASH_MULTIPLIERS,
            (2, 4, 2),
            "I32",
            Transform.INT64_WORDS,
            "deepseek41.ple.layer_multipliers",
        ),
        _tensor(
            HEAD_SIZES,
            (2, ENGRAM_HEADS, 2),
            "I32",
            Transform.INT64_WORDS,
            "deepseek41.ple.head_vocab_sizes",
        ),
        _tensor(
            HEAD_OFFSETS,
            (2, ENGRAM_HEADS, 2),
            "I32",
            Transform.INT64_WORDS,
            "deepseek41.ple.head_offsets",
        ),
        _tensor(KEPT_EXPERTS, (LAYERS, EXPERTS), "I32", Transform.KEPT_EXPERTS),
    ]
    for layer in range(LAYERS):
        p, b = f"text/layers/{layer}/", f"blk.{layer}."
        plans += [
            direct(p + "attention_norm", b + "attn_norm.weight"),
            direct(p + "hc_attention/fn", b + "hc_attn_fn.weight"),
            direct(p + "hc_attention/base", b + "hc_attn_base.weight"),
            direct(p + "hc_attention/scale", b + "hc_attn_scale.weight"),
            w8(p + "attention/q_a", b + "attn_q_a.weight"),
            direct(p + "attention/q_a_norm", b + "attn_q_a_norm.weight"),
            q5k(p + "attention/q_b", b + "attn_q_b.weight"),
            w8(p + "attention/kv", b + "attn_kv.weight"),
            direct(p + "attention/kv_norm", b + "attn_kv_a_norm.weight"),
            direct(p + "attention/sinks", b + "attn_sinks.weight"),
        ]
        if layer in COMPRESSOR_LAYERS:
            plans += [direct(p + "compressor/kv", b + "attn_compressor_kv.weight")]
            if layer in COMPRESSOR_GATE_LAYERS:
                plans += [direct(p + "compressor/gate", b + "attn_compressor_gate.weight")]
            plans += [
                direct(p + "compressor/norm", b + "attn_compressor_norm.weight"),
                direct(p + "indexer/key", b + "indexer.attn_k.weight"),
                direct(p + "indexer/key_norm", b + "indexer.k_norm.weight"),
            ]
        if layer in INDEXER_LAYERS:
            plans += [
                direct(p + "indexer/query_b", b + "indexer.attn_q_b.weight"),
                direct(p + "indexer/head_weights", b + "indexer.proj.weight"),
            ]
        plans += [
            q5k(
                p + "attention/output_a",
                b + "attn_output_a.weight",
                (OUTPUT_GROUPS, OUTPUT_RANK, HEADS * HEAD_DIM // OUTPUT_GROUPS),
            ),
            q5k(p + "attention/output_b", b + "attn_output_b.weight"),
        ]
        if layer in ENGRAM_LAYERS:
            plans += [
                q5k(p + "engram/kv", b + "engram_kv.weight"),
                direct(p + "engram/gate", b + "engram_gate.weight"),
            ]
        plans += [
            direct(p + "ffn_norm", b + "ffn_norm.weight"),
            direct(p + "hc_ffn/fn", b + "hc_ffn_fn.weight"),
            direct(p + "hc_ffn/base", b + "hc_ffn_base.weight"),
            direct(p + "hc_ffn/scale", b + "hc_ffn_scale.weight"),
            direct(p + "router/gate", b + "ffn_gate_inp.weight"),
            direct(p + "router/bias", b + "exp_probs_b.bias"),
            q5k(p + "shared_expert/gate", b + "ffn_gate_shexp.weight"),
            q5k(p + "shared_expert/up", b + "ffn_up_shexp.weight"),
            q5k(p + "shared_expert/down", b + "ffn_down_shexp.weight"),
            _tensor(
                p + "routed_experts/gate_up",
                (EXPERTS, 2 * INTERMEDIATE, HIDDEN),
                "GGML_" + gate_up_codec(layer),
                Transform.IQ_GATE_UP,
                b + "ffn_gate_exps.weight",
                b + "ffn_up_exps.weight",
            ),
            _tensor(
                p + "routed_experts/down",
                (EXPERTS, HIDDEN, INTERMEDIATE),
                "GGML_" + down_codec(layer),
                Transform.IQ_DOWN,
                b + "ffn_down_exps.weight",
            ),
        ]
    ingested = {s for plan in plans for s in plan.sources if s in sources}
    if ingested | EXCLUDED_TENSORS != set(sources) or ingested & EXCLUDED_TENSORS:
        raise AssertionError("artifact plan does not account for every source tensor exactly once")
    return tuple(plans)
