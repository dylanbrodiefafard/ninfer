"""Decision-position panel (the c3tests manifest) and metric definitions.

Positions, targets and labels come from `<c3tests priv>/panel/manifest.json` (written by
c3tests/prep.py). Token text is never read or printed; only IDs are loaded.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PANEL = Path("/home/battlefront/ai/deepseek-1214-calib/private/c3-tests-20261219-173141/panel")
EOS, TC = 1, 128822
WINDOW = 128
TARGETS = {"tc": TC, "eos": EOS}


@dataclass
class Seq:
    name: str
    path: str
    length: int
    replay_start: int  # 0 = full prefill; else decoder rows start here (prompt - 128)
    probes: list  # [{"pos", "target", "label"}]

    def ids(self):
        ids = np.fromfile(self.path, dtype="<u4", count=self.length).astype(np.int64)
        if len(ids) != self.length:
            raise ValueError(f"{self.name}: short token file")
        return ids

    def probe_rows(self):
        return np.array([p["pos"] for p in self.probes], dtype=np.int64) - self.replay_start


def load(names, manifest=PANEL / "manifest.json", max_tokens=None, labels=None):
    doc = json.loads(Path(manifest).read_text())
    found = {}
    for g in doc["groups"]:
        if g["replay"]:
            start = max(0, g["prompt_length"] - WINDOW)
            for c in g["continuations"]:
                found[c["name"]] = Seq(c["name"], c["path"], c["length"], start, c["probes"])
        else:
            found[g["name"]] = Seq(g["name"], g["prompt"], g["prompt_length"], 0, g["probes"])
    out = []
    for n in names:
        s = found[n]
        if labels:
            s.probes = [p for p in s.probes if p["label"] in labels]
        if max_tokens is not None and s.length > max_tokens:
            if s.replay_start:
                raise ValueError("truncating a replay sequence is not supported")
            s.length = max_tokens
            s.probes = [p for p in s.probes if p["pos"] < max_tokens]
        if not s.probes:
            raise ValueError(f"{n}: no probes left")
        out.append(s)
    return out


def all_names(manifest=PANEL / "manifest.json"):
    doc = json.loads(Path(manifest).read_text())
    names = []
    for g in doc["groups"]:
        if g["replay"]:
            names += [(c["name"], c["length"]) for c in g["continuations"]]
        else:
            names.append((g["name"], g["prompt_length"]))
    return names
