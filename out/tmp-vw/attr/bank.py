"""Weight access for attribution: source 1214 safetensors and one packed decomp build (c2 default).

Reuses the sealed measurement readers (Source, PackedWeights, ExpertDecode, LayerWeights.dense)
the way `bos14.py` does. Source experts load lazily per expert (the full source bank is 7 GB per
layer; CPU checks need only the routed ones).
"""

import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

TMPVW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TMPVW))

import numpy as np  # noqa: E402
import stage1_kl  # noqa: E402,F401  (puts the sealed measurement reference on tools.reference)
import torch  # noqa: E402
from stage1 import SOURCE  # noqa: E402
from stage1_kl_weights import PackedWeights  # noqa: E402
from tools.reference.deepseek_v4_1_flash.measure_forward import LayerWeights  # noqa: E402
from tools.reference.deepseek_v4_1_flash.measure_math import ExpertDecode  # noqa: E402
from tools.reference.deepseek_v4_1_flash.measure_weights import (  # noqa: E402
    ROUTER,
    SOURCE_EXPERTS,
    read_keep,
)

import core  # noqa: E402
from tools.artifact.container import Artifact  # noqa: E402
from tools.convert.deepseek_v4_1_flash.profiles import DECOMP, native_ids  # noqa: E402
from tools.reference.deepseek_v4_1_flash import measure_1214 as base  # noqa: E402
from tools.reference.deepseek_v4_1_flash.engram import (  # noqa: E402
    build_compressed_token_map,
    derive_constants,
)

ref = base.ref
RUN = TMPVW.parents[2] / "deepseek-1214-max-c2/out/tmp-vw/runs/max-max-1214-protected-02"


class Model(ExitStack):
    """Process-wide handles: source reader, c2 artifact, keep/native sets, decoders."""

    def __init__(self, device, run=RUN):
        super().__init__()
        self.device = device
        self.files = self.enter_context(base.ReadFiles())
        self.source = base.Source(SOURCE, self.files)
        token_map, _ = build_compressed_token_map(SOURCE / "tokenizer.json")
        self.constants = derive_constants(np.asarray(token_map, dtype=np.int64))
        self.artifact = self.enter_context(Artifact.open(str(run / "step2/superset.ninfer")))
        self.keep = [sorted(k) for k in read_keep(run / "step1/keep.json", max_experts=320)]
        self.quant = PackedWeights(self.artifact, self.source, self.keep, DECOMP)
        self.natives = [frozenset(native_ids(self.artifact, L, DECOMP)) for L in range(40)]
        self.decode = ExpertDecode(device)
        timing = base.Timing(device)
        self.pages = base.PageReads(self, timing, 1 << 30, ())
        self.cache_banks = False
        self._banks = {}

    def bank(self, L):
        if not self.cache_banks or (self.cache_banks is not True and L not in self.cache_banks):
            return Bank(self, L)
        if L not in self._banks:
            self._banks[L] = Bank(self, L)
        return self._banks[L]

    def packed_policy(self, L):
        return core.Policy(allowed=frozenset(self.keep[L]), natives=self.natives[L])

    def full_policy(self, _L):  # same signature as packed_policy
        return core.Policy(
            dense_src=frozenset(core.DENSE_CLASSES),
            allowed=None,
            src_experts=frozenset(range(SOURCE_EXPERTS)),
        )

    # ------------------------------------------------------------ non-layer weights

    def embedding(self, ids, packed):
        ids = np.asarray(ids)
        if packed:
            return self.quant.rows("token_embd.weight", ids, self.device).to(torch.bfloat16)
        return self.source.weight("embed.weight", self.device, ids).to(torch.bfloat16)

    def head(self, packed):
        if packed:
            return (
                self.quant.dense("output_norm.weight", self.device).float(),
                self.quant.dense("output.weight", self.device, torch.bfloat16),
            )
        return (
            self.source.weight("norm.weight", self.device).float(),
            self.source.weight("head.weight", self.device).to(torch.bfloat16),
        )

    def engram_rows(self, L, path, length, *, lo=0, hi=None):
        """Decode one source Engram tile with its preceding token history."""
        session = base.Session(Path(path), 0, length, True)
        window = base.Window(session, lo, length if hi is None else hi)
        encoded = base.engram_tile([window], L, self.source, None, self.constants, self.pages)
        block = SimpleNamespace(variant="full", bank=None)
        e = base.decode_engram(encoded, 0, block, self.device)
        return e.reshape(window.rows, -1)


class Bank:
    """One resident layer: dense tensors (source and packed), router, expert records."""

    dense = LayerWeights.dense

    def __init__(self, model, L, *, iq=True):
        self.model, self.layer, self.device = model, L, model.device
        self.source, self.quant, self.decode = model.source, model.quant, model.decode
        self.cache = {}
        self.freqs = torch.as_tensor(ref.rope_freqs(ref.COMPRESS_RATIOS[L]), device=self.device)
        self.src_bank = {}
        self.iq_bank = model.quant.experts(L, self.device) if iq else None
        self.native_bank = model.quant.native(L, self.device)
        keep = torch.tensor(model.keep[L], device=self.device)
        gate, bias = (self.dense(n, False) for n in ROUTER[:2])
        for suffix, src in zip(ROUTER[:2], (gate, bias), strict=True):
            if not torch.equal(self.dense(suffix, True)[keep], src[keep]):
                raise ValueError(f"layer {L}: packed {suffix} differs from the source keep rows")
        self._router = (gate.float(), bias.float())

    def router(self):
        g, b = self._router
        return (g, b) if core.CFG.quant else (g.to(core.CFG.dtype), b.to(core.CFG.dtype))

    def allowed_mask(self, policy):
        mask = torch.zeros(SOURCE_EXPERTS, dtype=torch.bool, device=self.device)
        if policy.allowed is None:
            mask[:] = True
        else:
            mask[list(policy.allowed)] = True
        return mask

    def load_source(self, ids):
        missing = sorted(set(ids) - set(self.src_bank))
        if not missing:
            return
        bank = self.source.experts(self.layer, missing, self.device)
        for slot, e in enumerate(missing):
            self.src_bank[e] = tuple((d[slot : slot + 1], s[slot : slot + 1]) for d, s in bank)

    def expert(self, e, kind):
        """(W1, W3, W2) as [in, out] for mm(z, W)."""
        if kind == "src":
            self.load_source([e])
            mats = [self.decode.mxfp4(d, s)[0] for d, s in self.src_bank[e]]
        elif kind == "native":
            index, planes = self.native_bank
            i = index[e : e + 1].long()
            if int(i) < 0:
                raise KeyError(f"{self.layer}:{e} is not a native record")
            mats = [self.decode.mxfp4(d[i], s[i])[0] for d, s in planes]
        else:
            if e not in self.model.keep[self.layer]:
                raise KeyError(f"{self.layer}:{e} is pruned")
            slots = torch.tensor([e], device=self.device)
            mats = [
                self.decode.gguf(data[slots], info).to(torch.bfloat16)[0]
                for data, info in self.iq_bank
            ]
        mats = [m.T for m in mats]
        return mats if core.CFG.quant else [m.to(core.CFG.dtype) for m in mats]
