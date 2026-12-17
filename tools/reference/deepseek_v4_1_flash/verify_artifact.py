"""P1 codec gate: every value of a `deepseek-v4.1-flash/gsq-rco-coder` artifact against the GGUF.

Independent of the converter: the object-to-source map below is restated from
`docs/maintainer/deepseek-v4.1-flash-artifact.md`, the GGUF side is decoded by `codecs.py` (the
S0 decoders, cross-checked against gguf-py) and the artifact side by `ninfer_decode.py` (written
from `storage-layouts.md`). Every weight of every tensor is decoded from both files and compared
bit for bit as float32; direct BF16/F32 words and I32 constants are compared word for word, and
the frontend vocabulary against the tokenizer metadata. The directory must hold exactly the
documented objects with their documented shapes, formats and layouts.

    python3 -m tools.reference.deepseek_v4_1_flash.verify_artifact \\
        --gguf-dir DIR --kept-experts KEEP.json --artifact PATH [--workers 8]

Writes `<artifact>.p1.json` and exits non-zero on any difference.
"""

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

from .codecs import decode
from .engram import EngramConstants
from .gguf_read import GGUFModel, coder_shards, kept_experts
from .ninfer_decode import PLANE_DECODERS, decode_q5k_rows, decode_w8_row_split, iq_plane_bytes

LAYERS, HIDDEN, INTER, EXPERTS, VOCAB = 40, 5120, 2304, 192, 129_280
EXPERTS_PER_TASK = 8
Q5K_ROWS_PER_TASK = 8192


def expected_objects() -> dict:
    """name -> (kind, shape, format, layout, source): the artifact reference's inventory."""
    out = {"frontend/bpe_vocabulary.json": ("resource", None, None, "raw-bytes-v1", "vocabulary")}

    def t(name, shape, fmt, source):
        layout = {
            "FP32": "contiguous-le-v1",
            "BF16": "contiguous-le-v1",
            "I32": "contiguous-le-v1",
            "W8G32_F16S": "row-split-k128-v1",
            "GGML_Q5_K": "ggml-block-rows-v1",
        }.get(fmt, "iq-lane-tiles-v1")
        out[name] = ("tensor", tuple(shape), fmt, layout, source)

    def hc(p, b, site, src):
        t(p + site + "/fn", (24, 4 * HIDDEN), "FP32", b + src + "_fn.weight")
        t(p + site + "/base", (24,), "FP32", b + src + "_base.weight")
        t(p + site + "/scale", (3,), "FP32", b + src + "_scale.weight")

    t("text/token_embedding", (VOCAB, HIDDEN), "GGML_Q5_K", "token_embd.weight")
    t("text/output_norm", (HIDDEN,), "FP32", "output_norm.weight")
    t("text/head", (VOCAB, HIDDEN), "GGML_Q5_K", "output.weight")
    t("text/engram/token_map", (VOCAB,), "I32", "token_map")
    t("text/engram/hash_multipliers", (2, 4, 2), "I32", "multipliers")
    t("text/engram/head_sizes", (2, 24, 2), "I32", "primes")
    t("text/engram/head_offsets", (2, 24, 2), "I32", "offsets")
    t("text/routed_experts/kept_experts", (LAYERS, EXPERTS), "I32", "kept_experts")
    gate_up_xs, gate_up_m = (
        {17, 19, 27, 34, 35, 38, 39},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 16, 20, 21, 30},
    )
    down_xxs, down_xs = {7, 8, 10, 18, 22, 25, 28, 38}, {23, 26, 33, 39}
    for layer in range(LAYERS):
        p, b = f"text/layers/{layer}/", f"blk.{layer}."
        # Payload order of the artifact reference, Sections 4 and 6.
        t(p + "attention_norm", (HIDDEN,), "FP32", b + "attn_norm.weight")
        hc(p, b, "hc_attention", "hc_attn")
        t(p + "attention/q_a", (1280, HIDDEN), "W8G32_F16S", b + "attn_q_a.weight")
        t(p + "attention/q_a_norm", (1280,), "FP32", b + "attn_q_a_norm.weight")
        t(p + "attention/q_b", (32768, 1280), "GGML_Q5_K", b + "attn_q_b.weight")
        t(p + "attention/kv", (512, HIDDEN), "W8G32_F16S", b + "attn_kv.weight")
        t(p + "attention/kv_norm", (512,), "FP32", b + "attn_kv_a_norm.weight")
        t(p + "attention/sinks", (64,), "FP32", b + "attn_sinks.weight")
        if layer in (2, 8, 14, 20):
            t(p + "compressor/kv", (512, HIDDEN), "BF16", b + "attn_compressor_kv.weight")
            if layer != 20:
                t(p + "compressor/gate", (512, HIDDEN), "BF16", b + "attn_compressor_gate.weight")
            t(p + "compressor/norm", (512,), "FP32", b + "attn_compressor_norm.weight")
            t(p + "indexer/key", (128, 512), "BF16", b + "indexer.attn_k.weight")
            t(p + "indexer/key_norm", (128,), "FP32", b + "indexer.k_norm.weight")
        if layer in (2, 8, 14, 20, 24, 28, 32, 36):
            t(p + "indexer/query_b", (4096, 1280), "BF16", b + "indexer.attn_q_b.weight")
            t(p + "indexer/head_weights", (32, HIDDEN), "BF16", b + "indexer.proj.weight")
        t(p + "attention/output_a", (8, 1024, 4096), "GGML_Q5_K", b + "attn_output_a.weight")
        t(p + "attention/output_b", (HIDDEN, 8192), "GGML_Q5_K", b + "attn_output_b.weight")
        if layer in (1, 14):
            t(p + "engram/kv", (25600, 6144), "GGML_Q5_K", b + "engram_kv.weight")
            t(p + "engram/gate", (4, HIDDEN), "FP32", b + "engram_gate.weight")
        t(p + "ffn_norm", (HIDDEN,), "FP32", b + "ffn_norm.weight")
        hc(p, b, "hc_ffn", "hc_ffn")
        t(p + "router/gate", (EXPERTS, HIDDEN), "BF16", b + "ffn_gate_inp.weight")
        t(p + "router/bias", (EXPERTS,), "FP32", b + "exp_probs_b.bias")
        t(p + "shared_expert/gate", (INTER, HIDDEN), "GGML_Q5_K", b + "ffn_gate_shexp.weight")
        t(p + "shared_expert/up", (INTER, HIDDEN), "GGML_Q5_K", b + "ffn_up_shexp.weight")
        t(p + "shared_expert/down", (HIDDEN, INTER), "GGML_Q5_K", b + "ffn_down_shexp.weight")
        gu = "IQ2_XS" if layer in gate_up_xs else "IQ1_M" if layer in gate_up_m else "IQ2_XXS"
        dn = "IQ2_XXS" if layer in down_xxs else "IQ2_XS" if layer in down_xs else "IQ1_M"
        t(
            p + "routed_experts/gate_up",
            (EXPERTS, 2 * INTER, HIDDEN),
            "GGML_" + gu,
            (b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight"),
        )
        t(
            p + "routed_experts/down",
            (EXPERTS, HIDDEN, INTER),
            "GGML_" + dn,
            b + "ffn_down_exps.weight",
        )
    return out


# --- Worker side --------------------------------------------------------------------------------

_STATE = {}


def text_gguf(gguf_dir: str, is_1214: bool) -> GGUFModel:
    if not is_1214:
        return GGUFModel(coder_shards(gguf_dir))
    stem = "DeepSeek-V4.1-Flash-1214-Coder-layout-IQ2_XXS-{:05d}-of-00006.gguf"
    return GGUFModel([Path(gguf_dir) / stem.format(i) for i in range(1, 6)], split_count=6)


def _init(gguf_dir: str, artifact: str, is_1214: bool):
    from tools.artifact.container import Artifact

    _STATE["gguf"] = text_gguf(gguf_dir, is_1214)
    _STATE["artifact"] = Artifact(artifact)


def _payload(name: str) -> np.ndarray:
    return np.frombuffer(_STATE["artifact"].payload(name), dtype=np.uint8)


def _same_bits(left: np.ndarray, right: np.ndarray) -> int:
    """Number of stored float32 values that differ bit for bit from the source or are not finite
    (every format here requires finite scales, so every valid weight is finite)."""
    if left.shape != right.shape:
        return max(left.size, right.size)
    differ = left.view(np.uint32) != right.view(np.uint32)
    return int(np.count_nonzero(differ | ~np.isfinite(left)))


def _expert_values(gguf, name, codec, expert, rows, k):
    """Expert `expert` of a stacked GGUF expert tensor (bytes [e S, (e + 1) S)) as [rows, K]."""
    expert_bytes = gguf.tensors[name].nbytes // EXPERTS
    return decode(codec, gguf.raw(name, expert * expert_bytes, expert_bytes)).reshape(rows, k)


def _task(task):
    kind, name, fmt, shape, source, first, count = task
    gguf = _STATE["gguf"]
    payload = _payload(name)
    if kind == "iq":
        rows, k = shape[1], shape[2]
        plane = iq_plane_bytes(fmt, rows, k)
        codec = fmt.removeprefix("GGML_")
        differ = values = 0
        for expert in range(first, first + count):
            stored = PLANE_DECODERS[fmt](payload[expert * plane : (expert + 1) * plane], rows, k)
            if isinstance(source, tuple):
                gate, up = (_expert_values(gguf, s, codec, expert, INTER, HIDDEN) for s in source)
                tiles = INTER // 8
                source_values = np.stack(
                    (gate.reshape(tiles, 8, HIDDEN), up.reshape(tiles, 8, HIDDEN)), axis=1
                ).reshape(2 * INTER, HIDDEN)
            else:
                source_values = _expert_values(gguf, source, codec, expert, rows, k)
            differ += _same_bits(stored, source_values)
            values += stored.size
        return name, fmt, values, differ
    if kind == "q5k":
        k = shape[-1]
        row_bytes = k // 256 * 176
        span = slice(first * row_bytes, (first + count) * row_bytes)
        source_bytes = np.asarray(gguf.raw(source, span.start, span.stop - span.start))
        stored = decode_q5k_rows(payload[span], count, k)
        source_values = decode("Q5_K", source_bytes).reshape(count, k)
        differ = _same_bits(stored, source_values)
        # ggml-block-rows-v1 stores the GGUF bytes unchanged; the decode alone is not injective.
        if not np.array_equal(payload[span], source_bytes):
            differ = max(differ, 1)
        return name, fmt, stored.size, differ
    if kind == "w8":
        rows, k = shape
        stored = decode_w8_row_split(payload, rows, k)
        source_values = decode("Q8_0", gguf.raw(source)).reshape(rows, k)
        return name, fmt, stored.size, _same_bits(stored, source_values)
    if kind == "direct":
        word = 4 if fmt == "FP32" else 2
        source_bytes = np.asarray(gguf.raw(source))
        same = payload.size == source_bytes.size and np.array_equal(payload, source_bytes)
        return name, fmt, payload.size // word, 0 if same else payload.size // word
    raise ValueError(kind)


def _tasks(objects: dict) -> list:
    tasks = []
    for name, (kind, shape, fmt, _layout, source) in objects.items():
        if kind != "tensor" or fmt == "I32":
            continue
        if fmt.startswith("GGML_IQ"):
            for first in range(0, EXPERTS, EXPERTS_PER_TASK):
                tasks.append(("iq", name, fmt, shape, source, first, EXPERTS_PER_TASK))
        elif fmt == "GGML_Q5_K":
            rows = int(np.prod(shape[:-1]))
            for first in range(0, rows, Q5K_ROWS_PER_TASK):
                count = min(Q5K_ROWS_PER_TASK, rows - first)
                tasks.append(("q5k", name, fmt, shape, source, first, count))
        elif fmt == "W8G32_F16S":
            tasks.append(("w8", name, fmt, shape, source, 0, 0))
        else:
            tasks.append(("direct", name, fmt, shape, source, 0, 0))
    # Largest first, so the pool ends evenly.
    weight = {"iq": 3, "q5k": 2, "w8": 1, "direct": 0}
    return sorted(tasks, key=lambda t: -weight[t[0]])


def _check_constants(artifact, gguf: GGUFModel, kept_path: Path) -> list[str]:
    """I32 constants and the vocabulary resource against the GGUF metadata and kept-experts JSON."""
    failures = []
    consts = EngramConstants.from_gguf_metadata(gguf.metadata)

    def words(name):
        return np.frombuffer(artifact.payload(name), dtype="<i4")

    pairs = {
        "text/engram/token_map": consts.token_map.astype("<i4"),
        "text/engram/hash_multipliers": consts.multipliers.astype("<i8").view("<i4"),
        "text/engram/head_sizes": consts.primes.astype("<i8").view("<i4"),
        "text/engram/head_offsets": consts.offsets.astype("<i8").view("<i4"),
        "text/routed_experts/kept_experts": np.asarray(kept_experts(kept_path), dtype="<i4"),
    }
    for name, expected in pairs.items():
        if not np.array_equal(words(name), expected.reshape(-1)):
            failures.append(name)
    vocabulary = json.loads(bytes(artifact.payload("frontend/bpe_vocabulary.json")).decode("utf-8"))
    meta = gguf.metadata
    if (
        set(vocabulary) != {"tokens", "token_types", "merges"}
        or vocabulary["tokens"] != list(meta["tokenizer.ggml.tokens"])
        or vocabulary["token_types"] != [int(v) for v in meta["tokenizer.ggml.token_type"]]
        or vocabulary["merges"] != list(meta["tokenizer.ggml.merges"])
    ):
        failures.append("frontend/bpe_vocabulary.json")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gguf-dir", required=True)
    parser.add_argument("--source", choices=("1017-coder", "1214"), default="1017-coder")
    parser.add_argument("--kept-experts", type=Path, required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    started = time.time()

    from tools.artifact.container import Artifact

    objects = expected_objects()
    artifact = Artifact(args.artifact)
    is_1214 = args.source == "1214"
    gguf = text_gguf(args.gguf_dir, is_1214)
    failures = []
    if (artifact.identity.model_id, artifact.identity.weights_id) != (
        "deepseek-v4.1-flash",
        "gsq-rco-coder",
    ):
        failures.append("identity")
    found = {obj.name: obj for obj in artifact.objects}
    if [obj.name for obj in artifact.objects] != list(objects):
        failures.append("object order differs from the artifact reference")
    if set(found) != set(objects):
        failures.append(
            f"object set: missing {sorted(set(objects) - set(found))[:4]}, "
            f"unexpected {sorted(set(found) - set(objects))[:4]}"
        )
    for name, (kind, shape, fmt, layout, _source) in objects.items():
        obj = found.get(name)
        if obj is None:
            continue
        if obj.kind != kind:
            failures.append(f"{name}: kind {obj.kind}, expected {kind}")
            continue
        got = (obj.encoding,) if kind == "resource" else (tuple(obj.shape), obj.format, obj.layout)
        want = (layout,) if kind == "resource" else (shape, fmt, layout)
        if got != want:
            failures.append(f"{name}: {got} != {want}")
    failures += _check_constants(artifact, gguf, args.kept_experts)

    tasks = _tasks(objects)
    totals: dict[str, list[int]] = {}
    with multiprocessing.get_context("fork").Pool(
        args.workers, initializer=_init, initargs=(args.gguf_dir, args.artifact, is_1214)
    ) as pool:
        for done, (name, fmt, values, differ) in enumerate(pool.imap_unordered(_task, tasks), 1):
            entry = totals.setdefault(fmt, [0, 0])
            entry[0] += values
            entry[1] += differ
            if differ:
                failures.append(f"{name}: {differ} values differ")
            if done % 200 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} tasks, {time.time() - started:.0f} s", flush=True)
    report = {
        "artifact": str(Path(args.artifact).resolve()),
        "objects": len(found),
        "values_by_format": {
            k: {"compared": v[0], "differing": v[1]} for k, v in sorted(totals.items())
        },
        "constants_and_vocabulary": "exact"
        if not any(f.startswith(("text/engram", "text/routed", "frontend")) for f in failures)
        else "differ",
        "failures": failures,
        "seconds": round(time.time() - started),
    }
    Path(args.artifact + ".p1.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
