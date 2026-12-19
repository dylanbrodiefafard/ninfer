"""The `mistral5-nano/mxfp4-mxfp8` object inventory and its source mapping.

`docs/maintainer/mistral5-nano-artifact.md` is the authority for every name, shape, format, row
order and source defined here. The block structure comes from the checkpoint's
`hybrid_layer_pattern` through the reference harness's parser
(`tools.reference.mistral5_nano.checkpoint.parse_blocks`), which also maps every block to the
sublayer prefixes its checkpoint tensors live under.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from tools.artifact.container import ResourceSpec, TensorSpec
from tools.reference.mistral5_nano.checkpoint import Block, parse_blocks

MODEL_ID = "mistral5-nano"
WEIGHTS_ID = "mxfp4-mxfp8"

DIM = 3072
BLOCKS = 40
VOCAB = 262144
EXPERTS = 512
MOE_BLOCKS = 28
LATENT = 768
EXPERT_INTERMEDIATE = 4096
DENSE_INTERMEDIATE = 12288
SHARED_INTERMEDIATE = 4096
GDP_QKV = 3072 + 9216 + 4608
GDP_GATE_DECAY_BETA = 1536 + 24 + 72
GDP_HEADS = 24
GDP_VALUE = 1536
ATTENTION_QUERY = 4096
ATTENTION_KV = 256
INDEX_QUERY = 512
INDEX_KEY = 128
INDEX_HEADS = 4
# The MTP head's one MoE layer stores its routed experts after the trunk's MoE blocks, as MoE
# ordinal MOE_BLOCKS of the shared record bank.
MTP_PREFIX = "mtp_layers.0."
ROUTED_RECORD_COUNT = (MOE_BLOCKS + 1) * EXPERTS

# Spec Section 0: the checkpoint's 72-sublayer pattern and the blocks the contract fixes.
HYBRID_LAYER_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
ATTENTION_BLOCKS = frozenset((3, 7, 12, 17, 22, 27, 32, 36))
DENSE_BLOCKS = frozenset((0, 1, 38, 39))
NO_FFN_BLOCKS = frozenset((2, 6, 11, 16, 21, 26, 31, 35))

TOKENIZER_RESOURCE = "frontend/tekken.json"
TOKENIZER_FILE = "tekken.json"
ROUTED_RECORDS = "text/routed_experts/records"
INDEX_FILENAME = "consolidated.safetensors.index.json"

BF16 = "BF16"
FP32 = "FP32"
MXFP8 = "FP8_E4M3FN_G32_UE8M0"
MXFP4 = "E2M1G32_UE8M0"
NVFP4 = "NVFP4"
_LAYOUTS = {
    BF16: "contiguous-le-v1",
    FP32: "contiguous-le-v1",
    MXFP8: "row-group-scale-v1",
    MXFP4: "moe-expert-tiles-ungated-v1",
    NVFP4: "blockscale-k16-m128x4-v1",
}

# Checkpoint expert tensors of one expert, relative to `{prefix}experts.{e}.`: up codes [I,H/2],
# up scales [I,H/32], down codes [H,I/2], down scales [H,I/32].
EXPERT_TENSORS = (
    ("w1.weight", (EXPERT_INTERMEDIATE, LATENT // 2)),
    ("w1.weight_scale", (EXPERT_INTERMEDIATE, LATENT // 32)),
    ("w2.weight", (LATENT, EXPERT_INTERMEDIATE // 2)),
    ("w2.weight_scale", (LATENT, EXPERT_INTERMEDIATE // 32)),
)


class Transform(enum.Enum):
    """Closed set of source-to-object transforms."""

    ROWS = "rows"  # exact words; a multi-source object concatenates the sources' rows in order
    # exact words of the sources' rows concatenated ([C, taps]) and stored transposed ([taps, C])
    TAP_MAJOR = "tap_major"
    WIDEN_FP32 = "widen_fp32"  # exact BF16 -> FP32
    MXFP8_STORED = "mxfp8_stored"  # MXFP8 with the stored qscale_weight (checked against the rule)
    MXFP8_RULE = "mxfp8_rule"  # MXFP8 with the ceil-power-of-two scale rule
    RESOURCE = "resource"
    ROUTED_RECORDS = "routed_records"  # checkpoint MXFP4 bytes -> ungated expert records
    # BF16 -> NVFP4 by the two-level max-abs encoder (tools/convert/common/nvfp4_quantize.py)
    NVFP4_MAXABS = "nvfp4_maxabs"


MXFP8_TRANSFORMS = frozenset((Transform.MXFP8_STORED, Transform.MXFP8_RULE))


@dataclass(frozen=True, slots=True)
class ObjectPlan:
    """One stored object: its spec, its checkpoint sources and how they become its words.

    ``sources`` are checkpoint tensor names (the frontend file name for a resource; empty for the
    routed records, whose sources `expert_tensor_names` enumerates). An `MXFP8_STORED` object's
    ``scales`` are the sources' `qscale_weight` tensors, one per source.
    """

    spec: TensorSpec | ResourceSpec
    transform: Transform
    sources: tuple[str, ...]
    scales: tuple[str, ...] = ()


def _tensor(
    name: str, shape: tuple[int, ...], numeric_format: str, transform: Transform, *sources: str
) -> ObjectPlan:
    scales = ()
    if transform is Transform.MXFP8_STORED:
        scales = tuple(source.removesuffix(".weight") + ".qscale_weight" for source in sources)
    return ObjectPlan(
        TensorSpec(name, shape, numeric_format, _LAYOUTS[numeric_format]),
        transform,
        sources,
        scales,
    )


def checked_blocks(pattern: str) -> list[Block]:
    """The 40 blocks of `pattern`, required to have the contract's structure (Section 2)."""

    if pattern != HYBRID_LAYER_PATTERN:
        raise ValueError("params.json hybrid_layer_pattern is not the registered pattern")
    blocks = parse_blocks(pattern)
    structure = (
        len(blocks),
        frozenset(block.index for block in blocks if block.mixer == "attention"),
        frozenset(block.index for block in blocks if block.ffn == "dense"),
        frozenset(block.index for block in blocks if block.ffn is None),
        sum(block.ffn == "moe" for block in blocks),
    )
    if structure != (BLOCKS, ATTENTION_BLOCKS, DENSE_BLOCKS, NO_FFN_BLOCKS, MOE_BLOCKS):
        raise ValueError("the hybrid_layer_pattern blocks differ from the contract's structure")
    return blocks


def routed_prefixes(blocks: list[Block]) -> tuple[str, ...]:
    """Checkpoint prefix of routed-record MoE ordinal `m` at index `m`: the trunk's MoE blocks in
    block order, then the MTP head's MoE layer."""

    # parse_blocks files every MoE tensor under the block's mixer sublayer (spec Section 0).
    trunk = tuple(block.mixer_prefix for block in blocks if block.ffn == "moe")
    return (*trunk, MTP_PREFIX)


def expert_tensor_names(prefix: str, expert: int) -> tuple[str, ...]:
    """Checkpoint names of `expert` under MoE `prefix`, in `EXPERT_TENSORS` order."""

    return tuple(f"{prefix}experts.{expert}.{suffix}" for suffix, _ in EXPERT_TENSORS)


def _attention_plans(out: str, attention: str) -> list[ObjectPlan]:
    """A sparse-MQA mixer's objects under `out` from its checkpoint `attention` prefix: the trunk's
    attention blocks and the MTP head share the structure."""

    indexer = attention + "indexer."
    return [
        _tensor(
            out + "attention/query",
            (ATTENTION_QUERY, DIM),
            MXFP8,
            Transform.MXFP8_STORED,
            attention + "wq.weight",
        ),
        _tensor(
            out + "attention/key_value",
            (2 * ATTENTION_KV, DIM),
            MXFP8,
            Transform.MXFP8_STORED,
            attention + "wk.weight",
            attention + "wv.weight",
        ),
        _tensor(
            out + "attention/output",
            (DIM, ATTENTION_QUERY),
            MXFP8,
            Transform.MXFP8_STORED,
            attention + "wo.weight",
        ),
        _tensor(
            out + "indexer/query_norm",
            (DIM,),
            BF16,
            Transform.ROWS,
            indexer + "q_input_norm.weight",
        ),
        _tensor(
            out + "indexer/query_norm_bias",
            (DIM,),
            BF16,
            Transform.ROWS,
            indexer + "q_input_norm.bias",
        ),
        _tensor(
            out + "indexer/query",
            (INDEX_QUERY, DIM),
            MXFP8,
            Transform.MXFP8_STORED,
            indexer + "wq_b.weight",
        ),
        _tensor(
            out + "indexer/key_weights",
            (INDEX_KEY + INDEX_HEADS, DIM),
            BF16,
            Transform.ROWS,
            indexer + "wk.weight",
            indexer + "weights_proj.weight",
        ),
        _tensor(
            out + "indexer/key_norm",
            (INDEX_KEY,),
            BF16,
            Transform.ROWS,
            indexer + "k_norm.weight",
        ),
        _tensor(
            out + "indexer/key_norm_bias",
            (INDEX_KEY,),
            BF16,
            Transform.ROWS,
            indexer + "k_norm.bias",
        ),
    ]


def _moe_plans(out: str, ffn: str) -> list[ObjectPlan]:
    """An MoE FFN's router, latent projections and shared expert under `out` from its checkpoint
    `ffn` prefix (its routed experts are records): the trunk's MoE blocks and the MTP head share
    the structure."""

    return [
        _tensor(out + "router", (EXPERTS, DIM), BF16, Transform.ROWS, ffn + "gate.weight"),
        _tensor(out + "router_bias", (EXPERTS,), FP32, Transform.ROWS, ffn + "router_biases"),
        _tensor(
            out + "latent_down",
            (LATENT, DIM),
            MXFP8,
            Transform.MXFP8_RULE,
            ffn + "routed_expert_down_proj.weight",
        ),
        _tensor(
            out + "latent_norm",
            (LATENT,),
            BF16,
            Transform.ROWS,
            ffn + "routed_expert_norm.weight",
        ),
        _tensor(
            out + "latent_up",
            (DIM, LATENT),
            MXFP8,
            Transform.MXFP8_RULE,
            ffn + "routed_expert_up_proj.weight",
        ),
        _tensor(
            out + "shared_up",
            (SHARED_INTERMEDIATE, DIM),
            MXFP8,
            Transform.MXFP8_STORED,
            ffn + "shared_experts.w1.weight",
        ),
        _tensor(
            out + "shared_down",
            (DIM, SHARED_INTERMEDIATE),
            MXFP8,
            Transform.MXFP8_STORED,
            ffn + "shared_experts.w2.weight",
        ),
    ]


def _block_plans(block: Block) -> list[ObjectPlan]:
    out = f"text/blocks/{block.index}/"
    mixer = block.mixer_prefix
    attention = mixer + "attention."
    plans = [
        _tensor(
            out + "mixer_read/logits",
            (3,),
            FP32,
            Transform.WIDEN_FP32,
            mixer + "attention_connection.reader.read_logit",
        ),
        _tensor(
            out + "mixer_read/norm", (DIM,), BF16, Transform.ROWS, mixer + "attention_norm.weight"
        ),
        _tensor(
            out + "mixer_write/write_logits",
            (3,),
            FP32,
            Transform.WIDEN_FP32,
            mixer + "attention_connection.writer.write_logit",
        ),
        _tensor(
            out + "mixer_write/retention_logits",
            (3,),
            FP32,
            Transform.WIDEN_FP32,
            mixer + "attention_connection.writer.discount.retention_logit",
        ),
    ]
    if block.mixer == "gdp":
        plans += [
            _tensor(
                out + "gdp/query_key_value",
                (GDP_QKV, DIM),
                MXFP8,
                Transform.MXFP8_RULE,
                *(attention + name + ".weight" for name in ("wq", "wk", "wv")),
            ),
            _tensor(
                out + "gdp/gate_decay_beta",
                (GDP_GATE_DECAY_BETA, DIM),
                MXFP8,
                Transform.MXFP8_RULE,
                *(attention + name + ".weight" for name in ("wo_gate", "w_decay", "w_beta")),
            ),
            _tensor(
                out + "gdp/convolution",
                (4, GDP_QKV),
                BF16,
                Transform.TAP_MAJOR,
                *(attention + name + ".weight" for name in ("q_conv1d", "k_conv1d", "v_conv1d")),
            ),
            _tensor(
                out + "gdp/a_log",
                (GDP_HEADS,),
                FP32,
                Transform.WIDEN_FP32,
                attention + "decay.A_log",
            ),
            _tensor(
                out + "gdp/dt_bias",
                (GDP_HEADS,),
                FP32,
                Transform.WIDEN_FP32,
                attention + "decay.dt_bias",
            ),
            _tensor(
                out + "gdp/output_norm",
                (GDP_VALUE,),
                BF16,
                Transform.ROWS,
                attention + "o_norm.weight",
            ),
            _tensor(
                out + "gdp/output",
                (DIM, GDP_VALUE),
                MXFP8,
                Transform.MXFP8_RULE,
                attention + "wo.weight",
            ),
        ]
    else:
        plans += _attention_plans(out, attention)
    if block.ffn is None:
        return plans
    ffn = block.ffn_prefix
    assert ffn is not None
    plans += [
        _tensor(
            out + "ffn_read/logits",
            (3,),
            FP32,
            Transform.WIDEN_FP32,
            ffn + "ffn_connection.reader.read_logit",
        ),
        _tensor(out + "ffn_read/norm", (DIM,), BF16, Transform.ROWS, ffn + "ffn_norm.weight"),
        _tensor(
            out + "ffn_write/write_logits",
            (3,),
            FP32,
            Transform.WIDEN_FP32,
            ffn + "ffn_connection.writer.write_logit",
        ),
        _tensor(
            out + "ffn_write/retention_logits",
            (3,),
            FP32,
            Transform.WIDEN_FP32,
            ffn + "ffn_connection.writer.discount.retention_logit",
        ),
    ]
    if block.ffn == "dense":
        plans += [
            _tensor(
                out + "ffn/up",
                (DENSE_INTERMEDIATE, DIM),
                MXFP8,
                Transform.MXFP8_STORED,
                ffn + "ffn.ffn.w1.weight",
            ),
            _tensor(
                out + "ffn/down",
                (DIM, DENSE_INTERMEDIATE),
                MXFP8,
                Transform.MXFP8_STORED,
                ffn + "ffn.ffn.w2.weight",
            ),
        ]
        return plans
    plans += [
        _tensor(
            out + "moe/shortcut_read/logits",
            (3,),
            FP32,
            Transform.WIDEN_FP32,
            ffn + "shortcut_moe_reader.read_logit",
        ),
        _tensor(
            out + "moe/shortcut_read/norm",
            (DIM,),
            BF16,
            Transform.ROWS,
            ffn + "shortcut_moe_pre_norm.weight",
        ),
    ]
    plans += _moe_plans(out + "moe/", ffn)
    return plans


def _mtp_plans() -> list[ObjectPlan]:
    """The MTP head's objects (spec Section 6): its input norms and projection, its sparse-MQA
    layer with its own indexer, its MoE FFN (routed experts are records of MoE ordinal
    MOE_BLOCKS), its output norm, and the draft head: an NVFP4 copy of the trunk's output head
    that only the greedy draft steps read. It shares the trunk's embedding."""

    out, layer = "mtp/", MTP_PREFIX
    return [
        _tensor(out + "input/embedding_norm", (DIM,), BF16, Transform.ROWS, "mtp_norm_e.weight"),
        _tensor(out + "input/hidden_norm", (DIM,), BF16, Transform.ROWS, "mtp_norm_h.weight"),
        _tensor(
            out + "input/projection",
            (DIM, 2 * DIM),
            MXFP8,
            Transform.MXFP8_STORED,
            "mtp_linear.weight",
        ),
        _tensor(
            out + "attention_norm", (DIM,), BF16, Transform.ROWS, layer + "attention_norm.weight"
        ),
        *_attention_plans(out, layer + "attention."),
        _tensor(out + "ffn_norm", (DIM,), BF16, Transform.ROWS, layer + "ffn_norm.weight"),
        _tensor(
            out + "moe/shortcut_norm",
            (DIM,),
            BF16,
            Transform.ROWS,
            layer + "shortcut_moe_pre_norm.weight",
        ),
        *_moe_plans(out + "moe/", layer),
        _tensor(out + "output_norm", (DIM,), BF16, Transform.ROWS, "mtp_norm.weight"),
        _tensor(out + "draft_head", (VOCAB, DIM), NVFP4, Transform.NVFP4_MAXABS, "output.weight"),
    ]


def build_inventory(blocks: list[Block], tokenizer_bytes: int) -> tuple[ObjectPlan, ...]:
    """Every object in directory order (contract, Section 4); blocks list objects in Section 5
    table order."""

    plans = [
        ObjectPlan(
            ResourceSpec(TOKENIZER_RESOURCE, "raw-bytes-v1", tokenizer_bytes),
            Transform.RESOURCE,
            (TOKENIZER_FILE,),
        ),
        _tensor(
            "text/token_embedding", (VOCAB, DIM), BF16, Transform.ROWS, "tok_embeddings.weight"
        ),
    ]
    for block in blocks:
        plans += _block_plans(block)
    plans += [
        _tensor(
            "text/final_read/logits",
            (3,),
            FP32,
            Transform.WIDEN_FP32,
            "wide_residual_readout.read_logit",
        ),
        _tensor("text/final_read/norm", (DIM,), BF16, Transform.ROWS, "norm.weight"),
        _tensor("text/output_head", (VOCAB, DIM), BF16, Transform.ROWS, "output.weight"),
        *_mtp_plans(),
        ObjectPlan(
            TensorSpec(
                ROUTED_RECORDS,
                (ROUTED_RECORD_COUNT, LATENT, EXPERT_INTERMEDIATE),
                MXFP4,
                _LAYOUTS[MXFP4],
            ),
            Transform.ROUTED_RECORDS,
            (),
        ),
    ]
    return tuple(plans)
