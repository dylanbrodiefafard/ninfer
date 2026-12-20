"""Score weight-scan candidates by M times their relative error in c2.

Run with the scan directory's source and decoder helpers (src.py, scan.py, dec.py) on PYTHONPATH.
Pass the output JSON path followed by the scan JSONL files.
"""

import collections
import json
import sys

import numpy as np
from dec import NATIVE_RECORD, Decoder, diag
from scan_jobs import unique_scan_jobs

from src import E2M1, Source

ART = {  # class -> (artifact name template, format, source name template, loader)
    "shared_w1": (
        "text/layers/{l}/shared_expert/gate",
        "GGML_Q5_K",
        "layers.{l}.ffn.shared_experts.w1",
        "fp8",
    ),
    "shared_w3": (
        "text/layers/{l}/shared_expert/up",
        "GGML_Q5_K",
        "layers.{l}.ffn.shared_experts.w3",
        "fp8",
    ),
    "shared_w2": (
        "text/layers/{l}/shared_expert/down",
        "GGML_Q5_K",
        "layers.{l}.ffn.shared_experts.w2",
        "fp8",
    ),
    "attn_q_a": ("text/layers/{l}/attention/q_a", "W8G32_F16S", "layers.{l}.attn.wq_a", "fp8"),
    "attn_q_b": ("text/layers/{l}/attention/q_b", "GGML_Q5_K", "layers.{l}.attn.wq_b", "fp8"),
    "attn_kv": ("text/layers/{l}/attention/kv", "W8G32_F16S", "layers.{l}.attn.wkv", "fp8"),
    "attn_o_a": ("text/layers/{l}/attention/output_a", "GGML_Q5_K", "layers.{l}.attn.wo_a", "fp8"),
    "attn_o_b": ("text/layers/{l}/attention/output_b", "GGML_Q5_K", "layers.{l}.attn.wo_b", "fp8"),
    "indexer_q_b": (
        "text/layers/{l}/indexer/query_b",
        "BF16",
        "layers.{l}.attn.indexer.wq_b",
        "fp8",
    ),
    "indexer_weights": (
        "text/layers/{l}/indexer/head_weights",
        "BF16",
        "layers.{l}.attn.indexer.weights_proj.weight",
        "bf16",
    ),
    "indexer_k": (
        "text/layers/{l}/indexer/key",
        "BF16",
        "layers.{l}.attn.indexer.wk.weight",
        "bf16",
    ),
    "compressor_kv": (
        "text/layers/{l}/compressor/kv",
        "BF16",
        "layers.{l}.attn.compressor.wkv.weight",
        "bf16",
    ),
    "compressor_gate": (
        "text/layers/{l}/compressor/gate",
        "BF16",
        "layers.{l}.attn.compressor.wgate.weight",
        "bf16",
    ),
    "engram_kv": ("text/layers/{l}/engram/kv", "GGML_Q5_K", "layers.{l}.engram.wkv", "fp8"),
    "hc_attn_fn": ("text/layers/{l}/hc_attention/fn", "FP32", "layers.{l}.hc_attn_fn", "f32"),
    "hc_ffn_fn": ("text/layers/{l}/hc_ffn/fn", "FP32", "layers.{l}.hc_ffn_fn", "f32"),
    "head": ("text/head", "GGML_Q5_K", "head.weight", "bf16"),
    "embed": ("text/token_embedding", "BF16", "embed.weight", "bf16"),
}
Q8_PER_ELEM = 34 / 32
Q5K_PER_ELEM = 176 / 256


def protect_bytes(codec, shape):
    n = int(np.prod(shape))
    if codec == "Q5_K":
        return dict(block_q8_0=272, tensor_to_q8_0=round(n * (Q8_PER_ELEM - Q5K_PER_ELEM)))
    if codec == "W8G32_F16S":
        return dict(group_bf16=64, tensor_to_bf16=int(n * 2 - n * (1 + 2 / 32)))
    if codec == "IQ4_NL":
        return dict(block_q8_0=34 - 18, row_fp8=264 - 144)
    return dict()


def checked_jobs(scan_files, src):
    """Yield one complete record set for each routed, dense and Engram scan job."""
    from scan import DENSE, ENG_CHUNK

    jobs = set()
    want = {
        ("routed", layer): {(f"routed_{p}", e) for e in range(384) for p in ("w1", "w3", "w2")}
        for layer in range(40)
    }
    for layer in range(40):
        want[("dense", layer)] = {
            (c, None)
            for c, nm, how, _ in DENSE
            if src.has(f"layers.{layer}.{nm}" + (".weight" if how == "fp8" else ""))
        }
    want[("big", "head.weight", "head")] = {("head", None)}
    want[("big", "embed.weight", "embed")] = {("embed", None)}
    for layer in (1, 14):
        rows = src.shape(f"layers.{layer}.engram.embed.weight")[0]
        for r0 in range(0, rows, ENG_CHUNK):
            want[("engram", layer, r0, min(ENG_CHUNK, rows - r0))] = None
    for row in unique_scan_jobs(scan_files):
        key = tuple(row["job"])
        if key not in want:
            raise ValueError(f"unexpected scan job {key}")
        expected = want[key]
        if expected is not None:
            got = collections.Counter((m["cls"], m["expert"]) for m in row["recs"])
            if got != dict.fromkeys(expected, 1):
                raise ValueError(f"scan job {key}: records missing or repeated")
        jobs.add(key)
        yield row
    missing = [key for key in want if key not in jobs]
    if missing:
        raise ValueError(f"scan jobs missing {missing[:5]} ({len(missing)})")


def main(scan_files, out):
    src = Source()
    D = Decoder()
    recs = []
    # Engram: bounded streaming merge. Per (layer, column) only the 8 largest |w| (with their row
    # RMS) are kept across chunks; row-ratio candidates keep the 4096 largest R per layer.
    eng_col = {}
    eng_colss = {}
    eng_row = collections.defaultdict(list)
    for r in checked_jobs(scan_files, src):
        if r["kind"] in ("routed", "dense"):
            for m in r["recs"]:
                for t in m["top"]:
                    recs.append((m["cls"], m["layer"], m["expert"], m["shape"], *t))
            continue
        layer = r["layer"]
        eng_colss[layer] = eng_colss.get(layer, 0) + np.array(r["colss"])
        cv = np.array(r["colv"])
        cr = np.array(r["colr"])
        crr = np.array(r["colrr"])  # [64, 256]
        if layer in eng_col:
            pv, pr, prr = eng_col[layer]
            cv = np.concatenate([pv, cv])
            cr = np.concatenate([pr, cr])
            crr = np.concatenate([prr, crr])
        o = np.argsort(-np.abs(cv), axis=0, kind="stable")[:8]
        eng_col[layer] = (
            np.take_along_axis(cv, o, 0),
            np.take_along_axis(cr, o, 0),
            np.take_along_axis(crr, o, 0),
        )
        eng_row[layer].extend((t[3], t[0], t[1], t[2]) for t in r["topR"])
        if len(eng_row[layer]) > 8192:
            eng_row[layer] = sorted(eng_row[layer], reverse=True)[:4096]
    for layer in eng_colss:
        rows = src.shape(f"layers.{layer}.engram.embed.weight")[0]
        crms = np.sqrt(eng_colss[layer] / rows)
        cand = {}
        cv, cr, crr = eng_col[layer]
        for i in range(cv.shape[0]):
            for c in range(256):
                v, row, rr = float(cv[i, c]), int(cr[i, c]), float(crr[i, c])
                cand[(row, c)] = (v, abs(v) / rr if rr else 0.0, abs(v) / crms[c])
        for R, row, c, v in sorted(eng_row[layer], reverse=True)[:4096]:
            cand[(row, c)] = (v, R, abs(v) / crms[c])  # both ratios computed for every coordinate
        for (row, c), (v, R, C) in cand.items():
            if max(R, C) >= 10:
                recs.append(("engram_embed", layer, None, [rows, 256], row, c, v, R, C))
    # dedupe by coordinate, keeping the larger M
    best = {}
    for t in recs:
        key = t[:3] + tuple(t[4:6])
        if key not in best or max(t[7], t[8]) > max(best[key][7], best[key][8]):
            best[key] = t
    uniq = list(best.values())
    print(len(uniq), "candidates", flush=True)
    stored, pruned = [], []
    blk_cache = {}
    for i, (cls, layer, e, shape, r, c, w, R, C) in enumerate(uniq):
        M = max(R, C)
        item = dict(cls=cls, layer=layer, expert=e, row=r, col=c, source=w, R=R, C=C, M=M)
        if cls.startswith("routed_"):
            part = cls[-2:]
            st, codec, blk, _ = D.routed_block(layer, e, part, r, c)
            item["c2"] = st
            if st == "pruned":
                item.update(rel=1.0, score=M, bytes=dict(native_record=NATIVE_RECORD))
                pruned.append(item)
                continue
            name = f"layers.{layer}.ffn.experts.{e}.{part}"
            key = (name, r)
            if key not in blk_cache:
                if len(blk_cache) > 4096:
                    blk_cache.clear()
                k = src.shape(name + ".weight")[1] * 2
                wb = src.raw(name + ".weight", r * k // 2, k // 2)
                sb = src.raw(name + ".scale", r * k // 32, k // 32)
                v = np.empty(k, np.float32)
                v[0::2] = E2M1[wb & 15]
                v[1::2] = E2M1[wb >> 4]
                blk_cache[key] = (
                    v.reshape(-1, 32) * np.ldexp(np.float32(1), sb.astype(np.int32) - 127)[:, None]
                ).ravel()
            x = blk_cache[key][c // 256 * 256 : c // 256 * 256 + 256]
            assert x[c % 256] == w
            dg = diag("MXFP4_E2M1" if codec == "MXFP4_E2M1" else codec, blk, x, c % 256)
            rb = D.record_bytes(layer, e)
            assert dg.get("block_rel_rmse", 0.0) < 1.0, (
                cls,
                layer,
                e,
                r,
                c,
                dg,
            )  # IQ1_M blocks reach ~0.45
            item.update(dg)
            item["bytes"] = (
                dict(native_record=NATIVE_RECORD, net_over_stored=NATIVE_RECORD - rb)
                if st != "native"
                else {}
            )
        elif cls == "engram_embed":
            item["c2"] = "tier_iq4nl"
            x = src.fp8(f"layers.{layer}.engram.embed", r, 1)[0][c // 32 * 32 : c // 32 * 32 + 32]
            assert x[c % 32] == np.float32(w), (x[c % 32], w)
            item.update(diag("IQ4_NL", D.tier_block(layer, r, c), x, c % 32))
            item["bytes"] = protect_bytes("IQ4_NL", shape)
        elif cls in ("engram_q", "engram_k"):
            # c2 stores only the folded FP32 gate q * k; the error is that of the product.
            q = src.bf16(f"layers.{layer}.engram.q_weight", r, 1)[0][c]
            kk = src.bf16(f"layers.{layer}.engram.k_weight", r, 1)[0][c]
            o = D.c.obj(f"text/layers/{layer}/engram/gate")
            g = float(D.c.read(o, (r * o.shape[-1] + c) * 4, 4).view("<f4")[0])
            prod = float(np.float32(q) * np.float32(kk))
            item.update(
                codec="FP32_folded_qk",
                decoded=g,
                rel=abs(g - prod) / abs(prod) if prod else 0.0,
                fit="exact" if g == prod else "rounded",
                c2="FP32_folded_qk",
                bytes={},
            )
        elif cls == "router":
            rowmap = {a: c_ for a, b_, c_ in D.c.rows[layer]}
            if r not in rowmap:
                item.update(c2="pruned", rel=1.0, score=M, bytes={})
                pruned.append(item)
                continue
            o = D.c.obj(f"text/layers/{layer}/router/decomp/gate")
            k = o.shape[-1]
            b = D.c.read(o, (rowmap[r] * k + c) * 2, 2)
            dg = diag("BF16", b, np.array([w], np.float32), 0)
            item.update(dg)
            item["c2"] = "BF16"
            item["bytes"] = {}
        else:
            aname, fmt, sname, how = ART[cls]
            aname = aname.format(l=layer)
            sname = sname.format(l=layer)
            k = shape[1]
            codec, b = D.dense_block(aname, fmt, r, c, k)
            if how == "fp8":
                rows = src.fp8(sname, r // 32 * 32, 32)
                xrow = rows[r % 32]
            elif how == "bf16":
                xrow = src.bf16(sname, r, 1)[0]
            else:
                xrow = src.f32(sname)[r].astype(np.float32)
            assert xrow[c] == np.float32(w), (cls, layer, r, c, xrow[c], w)
            if codec == "Q5_K":
                x, j = xrow[c // 256 * 256 : c // 256 * 256 + 256], c % 256
            elif codec == "W8":
                x, j = xrow[c // 32 * 32 : c // 32 * 32 + 32], c % 32
            else:
                x, j = xrow[c : c + 1], 0
            dg = diag(codec, b, x, j)
            item.update(dg)
            item["c2"] = dg["codec"]
            assert dg.get("block_rel_rmse", 0.0) < 0.5, (
                cls,
                layer,
                r,
                c,
                dg,
            )  # catches a wrong block offset
            item["bytes"] = protect_bytes(dg["codec"], shape)
        item["score"] = M * item["rel"]
        stored.append(item)
        if i % 2000 == 0:
            print(i, flush=True)
    stored.sort(key=lambda t: -t["score"])
    pruned.sort(key=lambda t: -t["M"])
    with open(out, "w") as stream:
        json.dump(dict(stored=stored, pruned=pruned), stream)
    print("stored", len(stored), "pruned", len(pruned))


if __name__ == "__main__":
    main(sys.argv[2:], sys.argv[1])
