"""Teacher-forced multi-arm reference forward for the c3 peak-link and decision-metric tests.

Layer-streamed (one layer's weights resident), all arms in one pass so expert decode is shared.
Built on the sealed measurement reference (Block, moe_tile, PackedWeights), imported only.

Arms (comma list):
  full    source weights everywhere
  null    full, with the input embedding perturbed at BF16 rounding level (noise floor)
  prsrc   c2 keep, source experts and dense tensors
  priq    c2 keep, packed experts (IQ + native MXFP4), source dense tensors, embedding and head
  packed  c2 decomp as packed: keep, experts, dense tensors, embedding and head
  pos0    packed, with position 0's residual and HC pre-mix copied from `full` after every layer
  add3    packed + 14:199, 16:3, 18:350 routable at source precision (MXFP4)
  t1      packed + all 12 census tier-1 records at source precision
  s:L:e   packed + one record L:e at source precision
  w0      packed + the 12 census tier-1 records (W0's protected set); same as t1
  w0b     w0 + DIAG-C3-MASSIVE SET_B;  w0a  w0 + SET_A
  w0ad    w0a minus the 64 discretionary IQ extras c3b drops to fund SET_A (c3b-drops.json);
          w0bd likewise with c3b-drops-setb.json when it exists
  w0ads   w0ad + the screen-2 add-back set (SCREEN2 below) at source precision
  iqbN    w0 with every kept record of layers 10N..10N+9 at source precision (N = 0..3)
  iqh1a   w0 with every kept record of layers 10..14 at source precision; iqh1b layers 15..19
  iqlL    w0 with every kept record of layer L at source precision (L = 0..39)
  pf-full   prompt rows: the full source model; continuation rows: w0
  pf-iqb1   prompt rows: iqb1; continuation rows: w0
  pf-prune  prompt rows: w0 with every pruned record restored at source; continuation rows: w0
  pf-w0     prompt and continuation rows: w0 (control: equals w0)
  pfx-rs    --phase-check only: pf-full with w0 in layer 20's replay source
  pfx-win   --phase-check only: pf-full with w0 in the replayed decoder window
  An added record that c2 keeps as IQ is upgraded to source MXFP4 in that arm only.

Groups come from the private manifest (prep.py). A replay group runs DeepSeek's bounded replay
prefill over its prompt (encoder layers 0-19 over every prompt row; layer 20's compressed rows
and index keys over every prompt row; decoder layers 20-39 over the last 128 prompt rows with
windows truncated there), then each continuation as decode (all 40 layers, attending the
prompt's state). A full group runs every layer over every row.

Outputs (numbers only) go to --out: per probe and arm log P(EOS, think-close, DSML, target),
argmax, entropy and KL(full || arm); attention mass on the learned sink, compressed row 0 and
window position 0 per layer and head; the overlap of each arm's index-selected set with full's,
its size and whether row 0 is selected, at index layers; propagated and same-input output errors
per class.

Engram rows are the source FP8 rows in every arm (as in bos14 and the measurement reference's
promoted variant); packed arms differ in the Engram projection and gate only.
"""

import argparse
import copy
import json
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from backend_policy import HEAD_MARGIN_NATS, capture_key
from c3panel import (
    panel_identity,
    panel_probes,
    parse_shard,
    partition,
    probe_key,
    read_groups,
    stream_specs,
)
from index_capture import IndexCapture
from integrity import (
    Repeats,
    Seals,
    Store,
    check_large_copies,
    inspect,
    log,
)

TMPVW = Path("/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2/out/tmp-vw")
sys.path.insert(0, str(TMPVW))

import numpy as np  # noqa: E402
import stage1_kl  # noqa: E402,F401  (puts the measurement reference first on tools.reference)
import torch  # noqa: E402
from expert_oracle import check_experts  # noqa: E402
from stage1 import SOURCE  # noqa: E402
from stage1_kl_weights import PackedWeights  # noqa: E402
from tools.reference.deepseek_v4_1_flash.measure_forward import (  # noqa: E402
    Block,
    LayerWeights,
    moe_tile,
    norm,
)
from tools.reference.deepseek_v4_1_flash.measure_math import mm, rope, state_quant  # noqa: E402
from tools.reference.deepseek_v4_1_flash.measure_weights import (  # noqa: E402
    ROUTER,
    SOURCE_EXPERTS,
    read_keep,
)

from tools.artifact.container import Artifact  # noqa: E402
from tools.convert.deepseek_v4_1_flash.profiles import DECOMP  # noqa: E402
from tools.reference.deepseek_v4_1_flash import measure_1214 as base  # noqa: E402
from tools.reference.deepseek_v4_1_flash.engram import (  # noqa: E402
    build_compressed_token_map,
    derive_constants,
)

ref = base.ref
RUN = TMPVW / "runs/max-max-1214-protected-02"
EOS, TC, DSML = 1, 128822, 128825
ADD3 = ((14, 199), (16, 3), (18, 350))
TIER1 = (
    (0, 16),
    (11, 335),
    (14, 199),
    (16, 3),
    (16, 375),
    (18, 315),
    (18, 350),
    (19, 316),
    (21, 43),
    (23, 315),
    (23, 319),
    (26, 31),
)
CHUNK = 4096
TILE = 4096
DECODER = ref.DECODER_FIRST_LAYER


@dataclass(frozen=True)
class Arm:
    name: str
    keep: bool = False
    experts_q: bool = False
    dense_q: bool = False
    io_q: bool = False  # embedding and head
    added: tuple = ()
    pos0: bool = False
    null: bool = False
    dropped: tuple = ()  # kept records removed from this arm's routable set
    band: tuple = ()  # layers whose kept records are all served at source precision
    restore_pruned: bool = False  # every pruned record routable again, at source precision
    # Prompt-phase configuration: prompt rows (encoder chunks, the replayed decoder window and
    # layer 20's replay source) use it; continuation rows, the embedding of continuation rows and
    # the head use this arm's own configuration.
    prompt: "Arm | None" = None
    # --phase-check only: the prompt-row call site ("replay_source" or "window", layer 20's two
    # consumers) that uses the continuation configuration instead, as a detectable mutation.
    mutate: str = ""


# DIAG-C3-SCREEN2.md / screen2-post.json: the 34 informative q=1 removal nominations neither core
# nor native in W0, codec nomination 15:29, and BOS routes 7:141, 15:70, 7:294 (35:282 is in SET_A).
SCREEN2 = tuple(
    tuple(map(int, r.split(":")))
    for r in [
        "2:159",
        "7:211",
        "7:304",
        "8:56",
        "9:6",
        "9:95",
        "10:215",
        "11:269",
        "15:284",
        "17:258",
        "18:157",
        "20:123",
        "21:207",
        "22:273",
        "23:178",
        "24:310",
        "24:350",
        "25:378",
        "26:262",
        "27:260",
        "28:132",
        "28:95",
        "29:67",
        "29:241",
        "30:318",
        "30:330",
        "31:360",
        "31:1",
        "32:229",
        "32:43",
        "33:95",
        "34:181",
        "35:340",
        "38:336",
        "15:29",
        "7:141",
        "15:70",
        "7:294",
    ]
)


def massive_set(name):
    import re

    text = (TMPVW / "DIAG-C3-MASSIVE.md").read_text()
    records = re.search(rf"^{name} = (\S+)", text, re.MULTILINE).group(1).split(",")
    return tuple((int(L), int(e)) for L, e, _ in (r.split(":") for r in records))


def read_drops(file):
    """Records as [[layer, expert], ...], ["L:e", ...], or either under a "drops"/"records" key."""
    data = json.loads((TMPVW / file).read_text())
    if isinstance(data, dict):
        data = data.get("iq_to_dropped", data.get("drops", data.get("records")))
    out = []
    for item in data:
        if isinstance(item, str):
            L, e = item.split(":")[:2]
        elif isinstance(item, dict):
            L, e = item["layer"], item["expert"]
        else:
            L, e = item[:2]
        out.append((int(L), int(e)))
    return tuple(sorted(out))


def parse_arm(name):
    base_arms = {
        "full": Arm("full"),
        "null": Arm("null", null=True),
        "prsrc": Arm("prsrc", keep=True),
        "priq": Arm("priq", keep=True, experts_q=True),
        "packed": Arm("packed", keep=True, experts_q=True, dense_q=True, io_q=True),
    }
    if name in base_arms:
        return base_arms[name]
    packed = dict(keep=True, experts_q=True, dense_q=True, io_q=True)
    if name == "pos0":
        return Arm("pos0", pos0=True, **packed)
    if name == "add3":
        return Arm("add3", added=ADD3, **packed)
    if name == "t1":
        return Arm("t1", added=TIER1, **packed)
    if name in ("pf-full", "pf-iqb1", "pf-prune", "pf-w0"):
        w0 = parse_arm("w0")
        first = {
            "pf-full": Arm("full"),
            "pf-iqb1": parse_arm("iqb1"),
            "pf-prune": replace(w0, restore_pruned=True),
            "pf-w0": w0,
        }[name]
        return replace(w0, name=name, prompt=replace(first, name=name))
    if name in ("pfx-rs", "pfx-win"):
        site = "replay_source" if name == "pfx-rs" else "window"
        return replace(parse_arm("pf-full"), name=name, mutate=site)
    if name in ("iqh1a", "iqh1b"):
        lo = 10 if name == "iqh1a" else 15
        return Arm(name, added=TIER1, band=tuple(range(lo, lo + 5)), **packed)
    if name.startswith("iql") and name[3:].isdigit() and int(name[3:]) < ref.N_LAYERS:
        return Arm(name, added=TIER1, band=(int(name[3:]),), **packed)
    if name in ("iqb0", "iqb1", "iqb2", "iqb3"):
        lo = 10 * int(name[-1])
        return Arm(name, added=TIER1, band=tuple(range(lo, lo + 10)), **packed)
    if name == "w0ads":
        arm = parse_arm("w0ad")
        added = tuple(sorted(set(arm.added) | set(SCREEN2)))
        assert not set(arm.dropped) & set(added), "a screen-2 record is a c3b drop"
        return Arm(name, added=added, dropped=arm.dropped, **packed)
    if name in ("w0ad", "w0bd"):
        arm = parse_arm(name[:-1])
        drops = read_drops("c3b-drops.json" if name == "w0ad" else "c3b-drops-setb.json")
        assert not set(drops) & set(arm.added), "a dropped record is also added"
        return Arm(name, added=arm.added, dropped=drops, **packed)
    if name in ("w0", "w0b", "w0a"):
        extra = {"w0": (), "w0b": massive_set("SET_B"), "w0a": massive_set("SET_A")}[name]
        return Arm(name, added=tuple(sorted(set(TIER1) | set(extra))), **packed)
    if name.startswith("s:"):
        _, L, e = name.split(":")
        return Arm(name, added=((int(L), int(e)),), **packed)
    raise ValueError(f"unknown arm {name}")


class LazySource:
    """A layer's source MXFP4 expert projection, read per expert on first use. Each record is
    read once per layer; `get` returns the packed (data, scales) rows for native IDs `slots`."""

    def __init__(self, source, layer, projection, device, seals=None):
        self.source, self.layer, self.device = source, layer, device
        self.seals = Seals() if seals is None else seals
        self.w = ("w1", "w3", "w2")[projection]
        self.cache = {}

    def get(self, slots):
        ids = slots.tolist()
        for eid in set(ids) - self.cache.keys():
            pre = f"layers.{self.layer}.ffn.experts.{eid}.{self.w}."
            self.cache[eid] = tuple(
                self.source.raw(pre + key, self.device) for key in ("weight", "scale")
            )
            for part in self.cache[eid]:
                self.seals.add(f"source expert {eid} {self.w}", part)
        return (
            torch.stack([self.cache[e][0] for e in ids]),
            torch.stack([self.cache[e][1] for e in ids]),
        )


class LW(LayerWeights):
    """One resident layer indexed by native expert ID: lazily read source MXFP4 records, the
    packed IQ bank, c2's native MXFP4 records, and source MXFP4 for the records an arm adds
    (`promoted_expert` serves the packed arms). Mirrors LayerWeights.__init__ with all 384 IDs,
    minus its eager source bank read."""

    def __init__(self, source, quant, layer, device, decode):
        self.source, self.quant, self.layer, self.device = source, quant, layer, device
        self.decode = decode
        self.cache = {}
        self.seals = Seals()
        native = list(range(SOURCE_EXPERTS))
        self.keep = torch.tensor(native, device=device, dtype=torch.long)
        self.base_ids = native
        self.lazy = [LazySource(source, layer, p, device, self.seals) for p in range(3)]
        self.source_bank = None
        self.quant_bank = quant.experts(layer, device)
        for p, (data, _) in enumerate(self.quant_bank or ()):
            self.seals.add(f"packed experts {p}", data)
        self.keep_slots = native
        src_router = tuple(self.dense(name, False) for name in ROUTER)
        self.pruned_router = src_router
        for suffix, expected in zip(ROUTER, src_router, strict=True):
            if not torch.equal(self.dense(suffix, True), expected):
                raise ValueError(f"layer {layer}: {suffix} differs from the source router")
        self.freqs = torch.as_tensor(ref.rope_freqs(ref.COMPRESS_RATIOS[layer]), device=device)
        self.seals.add("rotary frequencies", self.freqs)
        self.native_bank = quant.native(layer, device)
        if self.native_bank is not None:
            for p, planes in enumerate(self.native_bank[1]):
                for part in planes:
                    self.seals.add(f"packed MXFP4 experts {p}", part)
        self.promoted_bank = dict.fromkeys(range(3))
        # Records served at source precision in the current moe_tile call (one arm group).
        self.added = torch.empty(0, dtype=torch.long, device=device)

    def dense(self, suffix, quantized):
        fresh = (suffix, quantized) not in self.cache
        weight = super().dense(suffix, quantized)
        if fresh:
            self.seals.add(f"{'packed' if quantized else 'source'} {suffix}", weight)
        return weight

    def experts(self, projection, slots, quantized):
        if quantized:
            return super().experts(projection, slots, True)
        return self.decode.mxfp4(*self.lazy[projection].get(slots))

    def promoted_expert(self, projection, slots):
        weights = self.experts(projection, slots, True)
        if self.native_bank is not None:
            index, planes = self.native_bank
            ids = index[slots]
            take = ids >= 0
            if take.any():
                data, scales = planes[projection]
                weights[take] = self.decode.mxfp4(data[ids[take]], scales[ids[take]])
        if len(self.added):
            add = torch.isin(slots, self.added)
            if add.any():
                weights[add] = self.experts(projection, slots[add], False)
        return weights.transpose(1, 2)


@dataclass
class StreamSwa(base.Swa):
    pending: torch.Tensor | None = None  # Unpaired normalized input for the ratio-2 compressor.


class ArmBlock(Block):
    """A stream's layer view under one arm, with probe capture in attention."""

    def __init__(self, bank, arm, source_ids, recorder):
        self.arm = arm
        self.recorder = recorder
        self.probe_rows = None  # local row -> probe key for the current window
        super().__init__(bank, "promoted" if arm.experts_q else "full", source_ids=source_ids)
        for part in (self.source_slots, *(self.source_router or ())):
            if part is not None:
                bank.seals.add(f"router of {arm.name}", part)

    def w(self, suffix):
        return self.bank.dense(suffix, self.arm.dense_q)

    def compress_window(self, x, pos, swa, main, keys):
        if self.ratio == 2:
            # An odd prompt leaves a pending row; each continuation completes its own pair.
            if swa.pending is not None:
                x = torch.cat((swa.pending, x))
                pos = torch.cat((pos[:1] - 1, pos))
            swa.pending = x[-1:].clone() if len(x) % 2 else None
        m, k = self.compressed(x, pos)
        first = swa.position // self.ratio
        main[first : first + len(m)] = m
        keys[first : first + len(k)] = k

    def attention(self, x, pos, swa, main, keys, selected, candidates):
        qr = norm(self.project("attn_q_a.weight", x, True), self.w("attn_q_a_norm.weight"))
        kv = norm(self.project("attn_kv.weight", x, True), self.w("attn_kv_a_norm.weight"))
        kv = state_quant(rope(kv, pos, self.bank.freqs), "fp8").to(torch.bfloat16)
        if self.L in ref.KV_SOURCES:
            self.compress_window(x, pos, swa, main, keys)
        pool = None
        evidence = {}
        if self.L in ref.INDEX_SOURCES:
            visible = (swa.position + len(x)) // self.ratio
            with self.timed("index"):
                decode = self.bank.decode
                capture = (
                    IndexCapture(decode.index_scores, self.probe_rows, swa.position, self.ratio)
                    if x.is_cuda and self.recorder.topk is not None and self.probe_rows
                    else None
                )
                if capture is not None:
                    decode.index_scores = capture
                try:
                    selected, pool = self.index(
                        x, qr, pos, keys[:visible], candidates, first_position=swa.position
                    )
                finally:
                    if capture is not None:
                        decode.index_scores = capture.reduce
                if capture is not None:
                    evidence = capture.finish(selected)
        previous = swa.kv
        history = len(previous)
        kv = torch.cat((previous, kv))
        start = swa.position - history
        win_columns = torch.arange(ref.WINDOW, device=x.device) - (ref.WINDOW - 1)
        sink = self.w("attn_sinks.weight")
        out = torch.empty_like(x)
        probes = self.probe_rows or {}
        for lo in range(0, len(x), 256):
            hi = min(lo + 256, len(x))
            q = self.project("attn_q_b.weight", qr[lo:hi], True).reshape(
                -1, ref.N_HEADS, ref.HEAD_DIM
            )
            q = rope(q, pos[lo:hi, None], self.bank.freqs).to(torch.bfloat16)
            o = torch.empty_like(q, dtype=torch.float32)
            for first in range(lo, hi, 32):
                end = min(hi, first + 32)
                win = pos[first:end, None] + win_columns - start
                gathered = kv[win.clamp_min(0)]
                valid = win >= 0
                indices = None
                if selected is not None and len(main):
                    indices = selected[first:end].long()
                    gathered = torch.cat((gathered, main[indices.clamp_min(0)]), dim=1)
                    valid = torch.cat((valid, indices >= 0), dim=1)
                score = mm(q[first - lo : end - lo], gathered.transpose(1, 2)) * ref.HEAD_DIM**-0.5
                score.masked_fill_(~valid[:, None], -torch.inf)
                prob = torch.cat((score, sink[None, :, None].expand(end - first, -1, -1)), dim=-1)
                prob = prob.softmax(dim=-1)
                o[first - lo : end - lo] = mm(prob[..., :-1], gathered)
                for r in range(first, end):
                    key = probes.get(r)
                    if key is None:
                        continue
                    p = prob[r - first].float()  # [heads, cols + 1]
                    wpos = pos[r] + win_columns  # absolute window positions
                    wvalid = valid[r - first, : ref.WINDOW]
                    win0 = (p[:, : ref.WINDOW] * ((wpos == 0) & wvalid)).sum(-1)
                    rec = {
                        "sink": p[:, -1],
                        "window": (p[:, : ref.WINDOW] * wvalid).sum(-1),
                        "win0": win0,
                    }
                    if indices is not None:
                        idx = indices[r - first]
                        comp = p[:, ref.WINDOW : -1]
                        rec["compressed"] = (comp * (idx >= 0)).sum(-1)
                        rec["row0"] = (comp * (idx == 0)).sum(-1)
                    self.recorder.attention(
                        self,
                        key,
                        rec,
                        selected[r]
                        if self.L in ref.INDEX_SOURCES and selected is not None
                        else None,
                        evidence.get(r),
                    )
            o = rope(o, pos[lo:hi, None], self.bank.freqs, inverse=True)
            out[lo:hi] = self.project(
                "attn_output_b.weight", self.output_a(o.reshape(hi - lo, ref.O_GROUPS, -1)), True
            )
            for r, key in probes.items():
                if lo <= r < hi:
                    self.recorder.output(self, key, "attention", out[r])
        swa.kv = kv[-(ref.WINDOW - 1) :].clone()
        swa.position += len(x)
        return out, selected, pool


ATTN_FIELDS = ("sink", "window", "win0", "compressed", "row0")


class Recorder:
    """Probe captures in arrays indexed [arm, probe, layer, ...]. `full` runs first in every tile,
    so its outputs and index selections at the current layer are the comparison reference."""

    def __init__(self, arms, keys, capture_topk):
        self.arms = [a.name for a in arms]
        self.index = {k: i for i, k in enumerate(keys)}
        A, N, L, H = len(arms), len(keys), ref.N_LAYERS, ref.N_HEADS
        self.attn = np.full((A, N, L, len(ATTN_FIELDS), H), np.nan, np.float32)
        # Index-selected rows: |S_arm & S_full| / |S_full|, |S_arm|, row 0 selected.
        self.sel = np.full((A, N, L, 3), np.nan, np.float32)
        self.topk = (
            np.full((A, N, len(ref.INDEX_SOURCES), ref.INDEX_TOPK), -1, np.int32)
            if capture_topk
            else None
        )
        self.topk_evidence = {}
        self.err = {}  # (arm, layer, key, cls) -> (relative L2 error, cosine) vs full
        self.full_out = {}
        self.full_sel = {}

    def new_layer(self):
        self.full_out = {}
        self.full_sel = {}

    def attention(self, block, key, rec, selected, evidence):
        a, n, L = self.arms.index(block.arm.name), self.index[key], block.L
        for f, name in enumerate(ATTN_FIELDS):
            if name in rec:
                self.attn[a, n, L, f] = rec[name].cpu().numpy()
        if selected is None:
            return
        rows = selected[selected >= 0].long()
        if self.topk is not None:
            # Membership matters here, not the score ordering of the chosen rows.
            slot = ref.INDEX_SOURCES.index(L)
            self.topk[a, n, slot, : len(rows)] = rows.sort().values.cpu().numpy()
            if evidence is not None:
                self.topk_evidence[capture_key(block.arm.name, key, L)] = evidence
        if block.arm.name == "full":
            self.full_sel[key] = rows
        ref_rows = self.full_sel.get(key)
        overlap = np.nan
        if ref_rows is not None and len(ref_rows):
            overlap = float(torch.isin(rows, ref_rows).sum()) / len(ref_rows)
        self.sel[a, n, L] = (overlap, len(rows), float((rows == 0).any()))

    def output(self, block, key, cls, value):
        value = value.detach().float().flatten()
        if block.arm.name == "full":
            self.full_out[(key, cls)] = value.clone()
            return
        ref_value = self.full_out.get((key, cls))
        if ref_value is None:
            return
        self.store(block.arm.name, block.L, key, cls, value, ref_value)

    def store(self, arm, layer, key, cls, value, ref_value):
        diff = (value - ref_value).norm() / ref_value.norm().clamp_min(1e-30)
        cos = torch.nn.functional.cosine_similarity(value, ref_value, dim=0)
        self.err[(arm, layer, key, cls)] = (float(diff), float(cos))


@dataclass
class Stream:
    """One row range of a group under one arm: a prompt, or one continuation."""

    path: Path
    lo: int  # first absolute position held
    hi: int
    X: torch.Tensor = None  # host [rows, HC, DIM] bf16 (row i = position lo + i)
    pre: torch.Tensor = None  # host [rows, HC] f32
    selected: torch.Tensor = None  # host [rows, INDEX_TOPK] int32
    pool: torch.Tensor = None  # host [rows, CANDIDATE_BLOCKS] int32 (decoder rows)
    main: torch.Tensor = None  # device compressed rows of this stream only
    keys: torch.Tensor = None
    swa: object = None  # end-of-stream window carry (prompt streams), for continuations
    probes: dict = field(default_factory=dict)  # absolute position -> probe key
    store: Store = field(default_factory=Store)  # row sums of X, pre, selected and pool
    seals: Seals = field(default_factory=Seals)  # of main and keys, from their source layer on


def tokens(path):
    return np.fromfile(path, dtype="<u4").astype(np.int64)


def null_draws(selected, owned):
    """Replay the seed-zero CPU draws of the filtered serial panel, in stream order."""
    gen = torch.Generator(device="cpu").manual_seed(0)
    pending = set(owned)
    for _, group in selected:
        name = group["name"]
        for seq, _, lo, hi, _, _ in stream_specs(group):
            shape = (hi - lo, ref.DIM)
            if name in owned:
                yield seq, torch.randint(-1, 2, shape, generator=gen, device="cpu")
            else:
                torch.randint(-1, 2, shape, generator=gen, device="cpu")
        pending.discard(name)
        if not pending:
            break


def layer_rows(group, stream, L):
    """Absolute [lo, hi) rows this stream runs at layer L."""
    if stream is group["prompt_stream"] and group["replay"] and L >= DECODER:
        return max(stream.lo, stream.hi - ref.WINDOW), stream.hi
    return stream.lo, stream.hi


def select_device(name):
    device = torch.device(name)
    if device.type == "cpu":
        return device, "cpu"
    if device.type != "cuda" or device.index is None:
        raise ValueError("select cpu or an explicit cuda:N (also for ROCm)")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    if torch.version.hip:
        if props.gcnArchName.split(":", 1)[0] != "gfx1201":
            raise RuntimeError("ROCm forward requires gfx1201")
        backend = "rocm"
    else:
        if "RTX 5090" not in props.name:
            raise RuntimeError("CUDA forward requires an RTX 5090")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        backend = "cuda"
    # The sealed reference uses BF16 GEMM operands with explicit FP32 output for both GPU
    # backends. Inductor derives its Triton target from the selected device, without CUDA hints.
    return device, backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--groups", default="", help="comma list of group-name prefixes")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bos-check", action="store_true", help="BOS only; per-layer row-0 peaks")
    ap.add_argument("--layers", type=int, default=ref.N_LAYERS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=parse_shard, default=(0, 1), help="zero-based i/n")
    ap.add_argument("--iq-check", action="store_true", help="also run the expert oracle on CPU")
    ap.add_argument(
        "--capture-topk",
        action="store_true",
        help="save probe selections and GPU index cutoff scores",
    )
    ap.add_argument(
        "--phase-check",
        action="store_true",
        help="CPU fixture for phase arms: layers 0..20 only (no head), prompt-row "
        "probes allowed, mutation arms allowed, residual and replay-source taps "
        "saved to OUT.taps.npz",
    )
    ap.add_argument("--dump-x", action="store_true", help="save final residuals at probe rows")
    args = ap.parse_args()
    arms = [parse_arm(a) for a in args.arms.split(",")]
    names = [a.name for a in arms]
    # Comparisons against full (errors, index overlap, KL, the pos0 patch) need full first. A run
    # without full reuses a deterministic earlier full run's log-probs and omits those fields.
    assert "full" not in names or names[0] == "full", "full must be the first arm"
    assert "full" in names or not any(a.pos0 for a in arms), "pos0 needs full"
    slot, count = args.shard
    if count > 1 and (
        args.bos_check
        or args.layers != ref.N_LAYERS
        or (names != ["full"] and not {"full", "packed"}.issubset(names))
    ):
        ap.error("shards require a complete forward with full alone, or with full and packed")
    if len(set(names)) != len(names):
        ap.error("duplicate arm")
    if not args.bos_check and args.manifest is None:
        ap.error("--manifest is required except for --bos-check")
    if args.phase_check and (
        args.device != "cpu" or args.layers != DECODER + 1 or args.bos_check or count > 1
    ):
        ap.error(
            f"--phase-check runs unsharded on --device cpu with --layers {DECODER + 1} (no head)"
        )
    if any(a.mutate for a in arms) and not args.phase_check:
        ap.error("mutation arms (pfx-*) require --phase-check")
    device, backend = select_device(args.device)
    keep_c2 = read_keep(RUN / "step1/keep.json", max_experts=320)
    for arm in arms:
        assert all(e in keep_c2[L] for L, e in arm.dropped), (arm.name, "drop not kept")

    def expand(a):
        """Resolve layer bands and restored pruned records to explicit source records."""
        extra = {(L, e) for L in a.band for e in keep_c2[L]}
        if a.restore_pruned:
            extra |= {
                (L, e)
                for L in range(ref.N_LAYERS)
                for e in range(SOURCE_EXPERTS)
                if e not in keep_c2[L]
            }
        if extra:
            a = replace(a, added=tuple(sorted(set(a.added) | extra)))
        return replace(a, prompt=expand(a.prompt)) if a.prompt is not None else a

    arms = [expand(a) for a in arms]
    t_start = time.monotonic()

    # Groups and streams.
    if args.bos_check:
        bos = args.out.with_suffix(".bos.u32")
        np.array([0], dtype="<u4").tofile(bos)
        selected = [
            (
                0,
                {
                    "name": "bos",
                    "prompt": str(bos),
                    "prompt_length": 1,
                    "replay": False,
                    "continuations": [],
                    "probes": [],
                },
            )
        ]
    else:
        selected = read_groups(args.manifest, args.groups)
    plan = partition(selected, count)
    group_order = [g["name"] for _, g in selected]
    groups = [g for _, g in plan[slot]]
    expected = panel_probes(selected)
    identity = panel_identity(selected)
    probe_meta = {key: meta for g in groups for key, meta in expected[g["name"]].items()}
    for g in groups:
        streams = [
            Stream(Path(path), lo, hi, probes={p["pos"]: probe_key(seq, p) for p in ps})
            for seq, path, lo, hi, ps, _ in stream_specs(g)
        ]
        g["prompt_stream"], *g["streams"] = streams

    # The head scores every probe with the continuation configuration, so a prompt-row probe of a
    # phase arm would be scored with the wrong weights.
    phased = any(a.prompt is not None for a in arms) and not args.phase_check
    if phased and any(g["prompt_stream"].probes for g in groups):
        ap.error("phase arms (pf-*) do not accept prompt-row probes")
    recorder = Recorder(arms, list(probe_meta), args.capture_topk)
    result = {
        "arms": names,
        "probes": probe_meta,
        "bos_peaks": [],
        "backend": backend,
        "device": str(device),
        "dump_x": args.dump_x,
        "group_order": group_order,
        "panel_identity": identity,
        "panel_probes": expected,
        "completed_groups": [],
        "arm_specs": [asdict(a) for a in arms],
        "layers": args.layers,
        "shard_groups": [[g["name"] for _, g in entries] for entries in plan],
        "shard": slot,
    }
    if args.capture_topk:
        result["topk_layers"] = ref.INDEX_SOURCES
        result["index_ratios"] = {L: ref.COMPRESS_RATIOS[L] for L in ref.INDEX_SOURCES}
        result["replay_from"] = {
            g["name"]: max(0, g["prompt_length"] - ref.WINDOW) for _, g in selected if g["replay"]
        }
        result["decoder_first"] = DECODER
        result["topk_width"] = ref.INDEX_TOPK
    global TAPS  # noqa: PLW0603 - run_group fills it for one --phase-check run
    TAPS = {} if args.phase_check else None
    repeats = Repeats()
    check_large_copies()
    with base.ReadFiles() as files, ExitStack() as stack, torch.inference_mode():
        source = base.Source(SOURCE, files)
        token_map, _ = build_compressed_token_map(SOURCE / "tokenizer.json")
        constants = derive_constants(np.asarray(token_map, dtype=np.int64))
        artifact = stack.enter_context(Artifact.open(str(RUN / "step2/superset.ninfer")))
        quant = PackedWeights(artifact, source, keep_c2, DECOMP)
        decode = base.ExpertDecode(device)
        tables = Seals()  # They serve every layer.
        for name, table in vars(decode).items():
            if isinstance(table, torch.Tensor):
                tables.add(f"decode table {name}", table)
        if device.type == "cuda" or args.iq_check:
            result["expert_oracle"] = check_experts(quant, device, decode)
            print("expert oracle", result["expert_oracle"], flush=True)
        timing = base.Timing(device)
        pages = base.PageReads(stack, timing, 1 << 30, ())
        state = {}  # (arm, group, stream index) -> Stream copy holding that arm's state
        draws = null_draws(selected, {g["name"] for g in groups}) if "null" in names else None
        for g in groups:
            for si, (s, spec) in enumerate(
                zip([g["prompt_stream"], *g["streams"]], stream_specs(g), strict=True)
            ):
                ids = tokens(s.path)[s.lo : s.hi]
                if len(ids) != s.hi - s.lo:
                    raise ValueError("token file is shorter than its manifest stream")
                orig = source.weight("embed.weight", device, ids).cpu()
                qrows = quant.rows("token_embd.weight", ids, device).to(torch.bfloat16).cpu()
                for arm in arms:
                    emb = qrows if phase(arm, si).io_q else orig
                    if arm.null:
                        seq, draw = next(draws)
                        if seq != spec[0] or draw.shape != emb.shape:
                            raise ValueError("null RNG replay disagrees with the embedding stream")
                        noise = draw.float() * 2.0**-7
                        emb = (emb.float() * (1 + noise)).to(torch.bfloat16)
                        del draw, noise
                    X = emb[:, None, :].expand(-1, ref.HC, -1).to(torch.bfloat16).contiguous()
                    pre = torch.zeros((len(ids), ref.HC))
                    pre[:, 0] = 1
                    st = Stream(s.path, s.lo, s.hi, X=X, pre=pre, probes=s.probes)
                    st.selected = torch.full((len(ids), ref.INDEX_TOPK), -1, dtype=torch.int32)
                    for name in ("X", "pre", "selected"):
                        st.store.seal(name, getattr(st, name))
                    state[(arm.name, g["name"], si)] = st
        if draws is not None and next(draws, None) is not None:
            raise ValueError("unconsumed null stream")
        for L in range(args.layers):
            t0 = time.monotonic()
            recorder.new_layer()
            bank = LW(source, quant, L, device, decode)
            bank.seals.entries += tables.entries  # With the sums from the start of the run.
            blocks = {}
            for arm in arms:
                for key, cfg in ((arm.name, arm), ((arm.name, PROMPT), arm.prompt)):
                    if cfg is None:
                        continue
                    ids = None
                    if cfg.keep:
                        ids = sorted(
                            (set(keep_c2[L]) | {e for (layer, e) in cfg.added if layer == L})
                            - {e for (layer, e) in cfg.dropped if layer == L}
                        )
                        if cfg.restore_pruned:
                            assert ids == list(range(SOURCE_EXPERTS)), "restore_pruned incomplete"
                    blocks[key] = ArmBlock(bank, cfg, ids, recorder)
            for g in groups:
                run_group(
                    L, g, arms, blocks, state, source, constants, pages, device, recorder, repeats
                )
                if args.layers - 1 == L:
                    result["completed_groups"].append(g["name"])
            if TAPS is not None and L >= DECODER - 1:
                # Residuals after this layer, as raw BF16 bits so the check compares exactly.
                for (name, gname, si), st in state.items():
                    TAPS[f"X{L}|{name}|{gname}|{si}"] = st.X.view(torch.int16).numpy().copy()
            if args.bos_check:
                result["bos_peaks"].append(
                    {
                        a.name: float(state[(a.name, "bos", 0)].X[0].float().abs().max())
                        for a in arms
                    }
                )
                print(
                    f"L{L:02d} "
                    + " ".join(f"{k} {v:.1f}" for k, v in result["bos_peaks"][-1].items()),
                    flush=True,
                )
            bank.seals.verify(f"weights of layer {L}")
            del blocks, bank
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"layer {L:02d}: {time.monotonic() - t0:.1f}s", flush=True)
        if TAPS is not None:
            np.savez(args.out.with_suffix(".taps.npz"), **TAPS)
        if args.dump_x:
            dump = {}
            for g in groups:
                for si, s in enumerate([g["prompt_stream"], *g["streams"]]):
                    for pos, key in s.probes.items():
                        for arm in arms:
                            st = state[(arm.name, g["name"], si)]
                            dump[f"{arm.name}|{key}"] = st.X[pos - st.lo].float().numpy()
            np.savez_compressed(args.out.with_suffix(".x.npz"), **dump)
        if not args.bos_check and args.layers == ref.N_LAYERS:
            result["head"] = head(
                groups, arms, state, source, quant, device, probe_meta, args.capture_topk
            )
    if args.capture_topk:
        result["topk_evidence"] = recorder.topk_evidence
    result["probe_order"] = list(recorder.index)
    result["attn_fields"] = ATTN_FIELDS
    result["errors"] = {"|".join(map(str, k)): v for k, v in recorder.err.items()}
    arrays = {"attn": recorder.attn.astype(np.float16), "sel": recorder.sel}
    if recorder.topk is not None:
        arrays["topk"] = recorder.topk
    np.savez_compressed(args.out.with_suffix(".npz"), **arrays)
    if device.type == "cuda":
        result["max_memory_reserved"] = torch.cuda.max_memory_reserved(device)
    result["integrity"] = {"repeated_tiles": repeats.tiles, "largest": repeats.largest}
    result["seconds"] = time.monotonic() - t_start
    args.out.write_text(json.dumps(result))
    print("done", result.get("max_memory_reserved"), round(result["seconds"]), flush=True)


def run_group(L, g, arms, blocks, state, source, constants, pages, device, recorder, repeats):
    ratio = ref.COMPRESS_RATIOS[L]
    prompt = g["prompt_stream"]
    P = prompt.hi
    names = [g["name"]] * (1 + len(g["streams"]))
    held = [state[(arm.name, g["name"], si)] for arm in arms for si in range(len(names))]
    # Per arm: KV-source buffers of the prompt (prompt-sized) persist in the prompt Stream.
    if ratio and L in ref.KV_SOURCES:
        for st in held:
            st.seals = Seals()
        for arm in arms:
            st = state[(arm.name, g["name"], 0)]
            st.main = torch.zeros((P // ratio, ref.HEAD_DIM), dtype=torch.bfloat16, device=device)
            st.keys = (
                torch.zeros((P // ratio, ref.INDEX_DIM), dtype=torch.bfloat16, device=device)
                if L in ref.INDEX_SOURCES
                else None
            )
            if g["replay"] and L == DECODER:
                replay_source(block_for(blocks, arm, 0, "replay_source"), st, device)
                if TAPS is not None:
                    # Before the replayed window overwrites rows [P - 128, P).
                    for part, t in (("main", st.main), ("keys", st.keys)):
                        TAPS[f"rs{L}|{part}|{arm.name}|{g['name']}"] = (
                            t.cpu().view(torch.int16).numpy().copy()
                        )
    # Prompt rows, in windows, then each continuation as one window from the prompt's end state.
    segments = []
    lo, hi = layer_rows(g, prompt, L)
    if g["replay"] and L >= DECODER:
        segments.append((0, lo, hi, True))
    else:
        for a in range(lo, hi, CHUNK):
            segments.append((0, a, min(hi, a + CHUNK), a == lo))
    for si, s in enumerate(g["streams"], start=1):
        segments.append((si, s.lo, s.hi, True))
    # Engram rows are arm-independent.
    if any(a.prompt is not None for a in arms):
        # Phase arms use different weights for prompt and continuation rows; keep each tile to
        # one phase so every arm's tile is computed with one configuration.
        tiles = [
            *tiles_of([x for x in segments if x[0] == 0]),
            *tiles_of([x for x in segments if x[0] != 0]),
        ]
    else:
        tiles = list(tiles_of(segments))
    # Prompt rows at decoder layers of a replay group are the replayed window.
    prompt_site = "window" if (g["replay"] and L >= DECODER) else "encoder"
    for tile in tiles:
        si0 = tile[0][0]
        site = prompt_site if si0 == 0 else None
        windows = []
        for si, a, b, _ in tile:
            s = prompt if si == 0 else g["streams"][si - 1]
            windows.append(base.Window(base.Session(s.path, 0, s.hi, True), a, b))
        encoded = (
            base.engram_tile(windows, L, source, None, constants, pages)
            if L in ref.ENGRAM_LAYERS
            else None
        )

        def compute(tile=tile, site=site, encoded=encoded):
            return compute_tile(L, g, arms, blocks, state, tile, site, encoded, device)

        pending = outputs = None  # Free the previous tile first.
        pending, outputs = checked_tile(L, g, arms, blocks, state, tile, held, compute, repeats)
        for arm in arms:
            parts, routes, shared = pending[arm.name]
            block = block_for(blocks, arm, si0, site)
            for key, (row, sh) in shared.items():
                recorder.output(block, key, "shared", sh)
                recorder.output(block, key, "routed", routes.out[row] - sh)
            for (si, a, b, _), (_, _, before, _, _), output in zip(
                tile, parts, outputs[arm.name], strict=True
            ):
                st = state[(arm.name, names[si], si)]
                at = slice(a - st.lo, b - st.lo)
                st.store.save("X", st.X, at, output.X, output.sums)
                st.store.save("pre", st.pre, at, before)
                repeats.record(arm.name, L, output.peaks)
                for pos, key in st.probes.items():
                    if a <= pos < b:
                        recorder.output(block, key, "residual", output.X[pos - a])
            # Same-input FFN error: this arm's weights on full's FFN input at the probe rows.
            if arm.name != "full" and shared and "full" in pending:
                local_ffn(
                    block, pending["full"], tile, names, state, recorder, phase(arm, si0, site)
                )
    # Position-0 patch: after the layer, copy full's row 0 into pos0 arms where row 0 ran.
    if lo == 0:
        for arm in arms:
            if arm.pos0:
                dst, srcs = state[(arm.name, g["name"], 0)], state[("full", g["name"], 0)]
                for name in ("X", "pre"):
                    getattr(dst, name)[0] = getattr(srcs, name)[0]
                    dst.store.sums[name][0] = srcs.store.sums[name][0]
    if ratio and L in ref.KV_SOURCES:
        for st in held:
            for name in ("main", "keys"):
                if getattr(st, name) is not None:
                    st.seals.add(f"compressed rows ({name}) of layer {L}", getattr(st, name))


def compute_tile(L, g, arms, blocks, state, tile, site, encoded, device):
    """One tile under every arm, from the stored rows: ({arm: (parts, routes, shared)}, {arm: [Output]})."""
    si0 = tile[0][0]
    pending = {}
    for arm in arms:
        block = block_for(blocks, arm, si0, site)
        parts = []
        for wi, (si, a, b, fresh) in enumerate(tile):
            st = state[(arm.name, g["name"], si)]
            pst = state[(arm.name, g["name"], 0)]
            parts.append(window(L, g, block, st, pst, si, a, b, fresh, encoded, wi, device))
        y = torch.cat([p[1] for p in parts])
        routes = block.route(y, [(0, len(y), True)])
        shared = {}
        off = 0
        for si, a, b, _ in tile:
            st = state[(arm.name, g["name"], si)]
            for pos, key in st.probes.items():
                if a <= pos < b:
                    shared[key] = (off + pos - a, routes.out[off + pos - a].clone())
            off += b - a
        pending[arm.name] = (parts, routes, shared)
    # One moe_tile per distinct set of source-precision records, installed on the bank for
    # that call only, so an upgrade of a kept record never reaches another arm.
    by_added = {}
    for a in arms:
        by_added.setdefault(added_at(phase(a, si0, site), L), []).append(pending[a.name][1])
    for added, routes in by_added.items():
        with_added(blocks, added, lambda r=routes: moe_tile(r))
    outputs = {}
    for arm in arms:
        parts, routes, _ = pending[arm.name]
        off, outputs[arm.name] = 0, []
        for (_, a, b, _), (h, _, before, post, mix) in zip(tile, parts, strict=True):
            X = ref.hc_post(routes.out[off : off + b - a], h, post, mix).bfloat16()
            outputs[arm.name].append(inspect(X, before, a, L))
            off += b - a
    return pending, outputs


REPEAT = True  # A driver that keeps sums over the tiles cannot compute one twice.


def checked_tile(L, g, arms, blocks, state, tile, held, compute, repeats):
    """`compute`, once more if its output is damaged. The stored rows still are the layer's inputs then."""
    prompts = [state[(arm.name, g["name"], 0)] for arm in arms]
    carried = [copy.copy(st.swa) for st in prompts]
    pending, outputs = compute()
    damage = describe(arms, tile, pending, outputs)
    if not damage:
        return pending, outputs
    where = f"layer {L} of {g['name']}"
    log(f"calculation: {where}: {damage}")
    next(iter(blocks.values())).bank.seals.verify(where)
    for st in held:
        st.seals.verify(where)
    if not REPEAT:
        raise FloatingPointError(f"damaged tile in {where}; this driver does not repeat one")
    before = [output.sums for arm in arms for output in outputs[arm.name]]
    # Attention replaces the tensors of this carry and does not write into them.
    for st, swa in zip(prompts, carried, strict=True):
        st.swa = swa
    del pending, outputs
    repeats.tiles += 1
    pending, outputs = compute()
    if damage := describe(arms, tile, pending, outputs):
        after = [output.sums for arm in arms for output in outputs[arm.name]]
        same = all(map(torch.equal, before, after))
        cause = (
            "the same bits again: the program or its inputs, not a chance error"
            if same
            else "other bits than before"
        )
        raise FloatingPointError(f"{where}: damaged twice, {cause}: {damage}")
    log(f"calculation: {where}: the repetition from the same inputs is good; the run goes on")
    return pending, outputs


def describe(arms, tile, pending, outputs):
    """Where the damaged rows of a tile are and where they came from; empty if there are none."""
    found = []
    for arm in arms:
        parts, routes, _ = pending[arm.name]
        off = 0
        for (si, a, b, _), part, output in zip(tile, parts, outputs[arm.name], strict=True):
            if bool(output.bad.any()):
                rows = output.bad.nonzero().flatten()
                attention, ffn = (
                    int((~x.isfinite()).flatten(1).any(1).sum())
                    for x in (part[0], routes.out[off : off + b - a])
                )
                found.append(
                    f"{arm.name}: {len(rows)} of {b - a} rows of stream {si}, the first {a + int(rows[0])}, "
                    f"largest {max(output.peaks):.3g}; not finite: {attention} after attention, "
                    f"{ffn} in the FFN output"
                )
            off += b - a
    return "; ".join(found)


PROMPT = "prompt"


TAPS = None  # --phase-check captures: residuals after layers 19..20 and layer 20's replay source


def uses_prompt(arm, si, site):
    """Whether stream si at call site `site` takes the arm's prompt configuration. Only a
    --phase-check mutation arm diverts one prompt-row site to the continuation configuration."""
    return si == 0 and arm.prompt is not None and not (arm.mutate and arm.mutate == site)


def phase(arm, si, site=None):
    """The configuration an arm applies to stream si (0 = the prompt stream) at a call site."""
    return arm.prompt if uses_prompt(arm, si, site) else arm


def block_for(blocks, arm, si, site=None):
    return blocks[(arm.name, PROMPT)] if uses_prompt(arm, si, site) else blocks[arm.name]


def added_at(arm, L):
    return tuple(sorted(e for (layer, e) in arm.added if layer == L))


def with_added(blocks, added, call):
    bank = (next(iter(blocks.values())) if isinstance(blocks, dict) else blocks).bank
    bank.added = torch.tensor(added, dtype=torch.long, device=bank.device)
    try:
        call()
    finally:
        bank.added = bank.added[:0]


def tiles_of(segments):
    tile, size = [], 0
    for seg in segments:
        n = seg[2] - seg[1]
        if tile and size + n > TILE:
            yield tile
            tile, size = [], 0
        tile.append(seg)
        size += n
    if tile:
        yield tile


def window(L, g, block, st, pst, si, a, b, fresh, encoded, wi, device):
    """Attention for rows [a, b) of a stream; returns (h, y, before, post, mix)."""
    ratio = block.ratio
    P = pst.hi
    if si == 0:
        if fresh:
            start = a if (g["replay"] and L >= DECODER) else 0
            st.swa = StreamSwa(
                torch.empty((0, ref.HEAD_DIM), device=device, dtype=torch.bfloat16), start
            )
        swa, main, keys = st.swa, pst.main, pst.keys
    else:
        # A continuation starts from the prompt's end-of-layer window and compressed rows.
        swa = StreamSwa(pst.swa.kv.clone(), pst.swa.position, pst.swa.pending)
        assert swa.position == P == a
        main = keys = None
        if ratio:
            total = b // ratio
            main = torch.zeros((total, ref.HEAD_DIM), dtype=torch.bfloat16, device=device)
            main[: P // ratio] = pst.main
            if st.main is not None and L not in ref.KV_SOURCES:
                main[P // ratio :] = st.main
            if pst.keys is not None:
                keys = torch.zeros((total, ref.INDEX_DIM), dtype=torch.bfloat16, device=device)
                keys[: P // ratio] = pst.keys
                if st.keys is not None and L not in ref.KV_SOURCES:
                    keys[P // ratio :] = st.keys
    rows = slice(a - st.lo, b - st.lo)
    if ratio and L not in ref.KV_SOURCES and fresh:
        for stream in (pst, st) if st is not pst else (pst,):
            stream.seals.verify(f"before layer {L}")
    X = st.store.load("X", st.X, rows, device)
    pre = st.store.load("pre", st.pre, rows, device)
    reads_selection = ratio and L not in ref.INDEX_SOURCES
    reads_candidates = L > ref.CANDIDATE_SOURCE and L in ref.INDEX_SOURCES
    selected = st.store.load("selected", st.selected, rows, device) if reads_selection else None
    candidates = st.store.load("pool", st.pool, rows, device) if reads_candidates else None
    block.base = True
    block.probe_rows = {pos - a: key for pos, key in st.probes.items() if a <= pos < b}
    e = base.decode_engram(encoded, wi, block, device) if encoded else None
    h, y, before, post, mix, sel, pool = block.window(
        X.reshape(-1, ref.HC, ref.DIM).float(), pre, e, swa, main, keys, selected, candidates
    )
    block.probe_rows = None
    if L in ref.INDEX_SOURCES:
        st.store.save("selected", st.selected, rows, sel)
    if pool is not None:
        if st.pool is None:
            st.pool = torch.full((st.hi - st.lo, ref.CANDIDATE_BLOCKS), -1, dtype=torch.int32)
            st.store.seal("pool", st.pool)
        st.store.save("pool", st.pool, rows, pool)
    if si != 0 and ratio and L in ref.KV_SOURCES:
        st.main = main[P // ratio :].clone()
        st.keys = keys[P // ratio :].clone() if keys is not None else None
    return h, y, before, post, mix


def replay_source(block, st, device):
    """Layer 20's compressed rows and index keys over every prompt row (replay prefill)."""
    for a in range(0, st.hi, CHUNK):
        b = min(st.hi, a + CHUNK)
        at = slice(a, b)
        X = st.store.load("X", st.X, at, device).reshape(-1, ref.HC, ref.DIM).float()
        x = norm(
            ref.hc_pre(X, st.store.load("pre", st.pre, at, device)), block.w("attn_norm.weight")
        )
        pos = torch.arange(a, b, device=device)
        m, k = block.compressed(x, pos)
        st.main[a // block.ratio : a // block.ratio + len(m)] = m
        st.keys[a // block.ratio : a // block.ratio + len(k)] = k


def local_ffn(block, full_pending, tile, names, state, recorder, arm):
    parts, _, _ = full_pending
    ys, keys = [], []
    off = 0
    for (si, a, b, _), p in zip(tile, parts, strict=True):
        st = state[("full", names[si], si)]
        for pos, key in st.probes.items():
            if a <= pos < b:
                ys.append(p[1][pos - a])
                keys.append(key)
        off += b - a
    if not ys:
        return
    y = torch.stack(ys)
    routes = block.route(y, [(0, len(y), True)])
    sh = routes.out.clone()
    with_added(block, added_at(arm, block.L), lambda: moe_tile([routes]))
    for i, key in enumerate(keys):
        ref_sh = recorder.full_out.get((key, "shared"))
        ref_rt = recorder.full_out.get((key, "routed"))
        for cls, val, ref_val in (
            ("local_shared", sh[i], ref_sh),
            ("local_routed", routes.out[i] - sh[i], ref_rt),
        ):
            if ref_val is None:
                continue
            recorder.store(arm.name, block.L, key, cls, val.float(), ref_val)


def head(groups, arms, state, source, quant, device, probe_meta, capture):
    dense = source.weight("head.weight", device)
    wnorm = source.weight("norm.weight", device).float()
    qdense = quant.dense("output.weight", device, torch.bfloat16)
    qnorm = quant.dense("output_norm.weight", device)
    seals = Seals()
    for name, weight in (
        ("head", dense),
        ("norm", wnorm),
        ("packed head", qdense),
        ("packed norm", qnorm),
    ):
        seals.add(name, weight)
    out = {}
    for g in groups:
        for si, s in enumerate([g["prompt_stream"], *g["streams"]]):
            if not s.probes:
                continue
            positions = sorted(s.probes)
            keys = [s.probes[p] for p in positions]
            hidden = {}
            for arm in arms:
                st = state[(arm.name, g["name"], si)]
                rows = [p - st.lo for p in positions]
                X = st.store.load("X", st.X, rows, device).reshape(-1, ref.HC, ref.DIM).float()
                pre = st.store.load("pre", st.pre, rows, device)
                hidden[arm.name] = ref.hc_pre(X, pre)
            laws = {}
            for arm in arms:
                w, n = (qdense, qnorm) if arm.io_q else (dense, wnorm)
                laws[arm.name] = torch.log_softmax(mm(norm(hidden[arm.name], n), w.T).float(), -1)
            has_full = "full" in laws
            if has_full:
                # Same-input head error: the packed head and norm on full's final hidden state.
                local = torch.log_softmax(mm(norm(hidden["full"], qnorm), qdense.T).float(), -1)
                full = laws["full"]
                pf = full.exp()
            for i, key in enumerate(keys):
                target = int(probe_meta[key]["target"])
                entry = {}
                for arm in arms:
                    lp = laws[arm.name][i]
                    entry[arm.name] = {
                        "eos": float(lp[EOS]),
                        "tc": float(lp[TC]),
                        "dsml": float(lp[DSML]),
                        "target": float(lp[target]),
                        "argmax": int(lp.argmax()),
                        "entropy": float(-(lp.exp() * lp).sum()),
                        "kl_full": float((pf[i] * (full[i] - lp)).sum())
                        if has_full
                        else float("nan"),
                    }
                    if capture:
                        delta = lp[entry[arm.name]["argmax"]] - lp
                        entry[arm.name]["argmax_near"] = (
                            torch.where(delta <= HEAD_MARGIN_NATS)[0].cpu().tolist()
                        )
                if has_full:
                    lp = local[i]
                    entry["local_head"] = {
                        "eos": float(lp[EOS]),
                        "tc": float(lp[TC]),
                        "kl_full": float((pf[i] * (full[i] - lp)).sum()),
                    }
                out[key] = entry
    seals.verify("output weights")
    return out


if __name__ == "__main__":
    main()
