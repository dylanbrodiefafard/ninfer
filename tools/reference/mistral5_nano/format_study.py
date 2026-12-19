"""S2 format study: candidate storage formats against the served function (oracle A).

Each variant of plans/mistral5-nano.md Section 4 runs teacher-forced over the same panels as
oracle A, and is scored per position by KL(oracle A || variant), top-1 agreement and the change in
next-token NLL. Oracle B is scored the same way, as the scale of the served function's own
quantization. The baseline's routed-expert counts feed `--prior` style hit-rate estimates: a
static placement of the N most frequent records under a prior panel's counts, evaluated on these
panels' lookups.

Panels are token files of native int32: `--text` files are cut into `--text-tokens` windows and
batched; each `--long` and `--chat PROMPT SEQUENCE` file runs alone, chat scored only over the
continuation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .checkpoint import Checkpoint
from .model import KvFormat, Mxfp8Class, Profile, Trunk

_SERVED = Profile.served()
VARIANTS = {
    "oracle-b": Profile(),
    "mxfp8-gdp": replace(_SERVED, mxfp8_extra=frozenset({Mxfp8Class.GDP})),
    "mxfp8-latent": replace(_SERVED, mxfp8_extra=frozenset({Mxfp8Class.LATENT})),
    "mxfp8-gdp-latent": replace(
        _SERVED, mxfp8_extra=frozenset({Mxfp8Class.GDP, Mxfp8Class.LATENT})
    ),
    "nvfp4-kv": replace(_SERVED, kv=KvFormat.NVFP4_G16),
    "w8a16": replace(_SERVED, mxfp8_activations=False),
    "candidate": replace(
        _SERVED,
        mxfp8_extra=frozenset({Mxfp8Class.GDP, Mxfp8Class.LATENT}),
        kv=KvFormat.NVFP4_G16,
        mxfp8_activations=False,
    ),
}
_ROWS = 256


@dataclass
class Panel:
    name: str
    tokens: torch.Tensor  # I64 [n, t]
    first_scored: int  # positions >= first_scored predict a scored next token


def load_tokens(path: Path) -> torch.Tensor:
    return torch.from_numpy(np.fromfile(path, dtype=np.int32).astype(np.int64))


def build_panels(args: argparse.Namespace) -> list[Panel]:
    panels = []
    windows = []
    for path in args.text:
        tokens = load_tokens(path)
        windows += [
            tokens[i : i + args.text_tokens]
            for i in range(0, len(tokens) - args.text_tokens + 1, args.text_tokens)
        ]
    if windows:
        panels.append(Panel("text", torch.stack(windows), 0))
    for path in args.long:
        panels.append(Panel(f"long:{path.name}", load_tokens(path)[None], 0))
    for prompt, sequence in args.chat:
        panels.append(
            Panel(
                f"chat:{sequence.name}", load_tokens(sequence)[None], len(load_tokens(prompt)) - 1
            )
        )
    return panels


def log_probs(hidden: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(hidden @ head.T, dim=-1)


def compare(
    base: torch.Tensor, other: torch.Tensor, panel: Panel, head: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Per scored position: KL(base || other), top-1 agreement and both NLLs."""
    kl, top1, nll_base, nll_other = [], [], [], []
    targets_all = panel.tokens[:, 1:].to(head.device)
    for seq in range(base.shape[0]):
        for start in range(panel.first_scored, base.shape[1] - 1, _ROWS):
            stop = min(start + _ROWS, base.shape[1] - 1)
            a = log_probs(base[seq, start:stop].to(head.device), head)
            b = log_probs(other[seq, start:stop].to(head.device), head)
            targets = targets_all[seq, start:stop, None]
            kl.append((a.exp() * (a - b)).sum(-1).cpu())
            top1.append((a.argmax(-1) == b.argmax(-1)).cpu())
            nll_base.append(-a.gather(-1, targets).squeeze(-1).cpu())
            nll_other.append(-b.gather(-1, targets).squeeze(-1).cpu())
    return {"kl": torch.cat(kl).double(), "top1": torch.cat(top1).double(),
            "nll_base": torch.cat(nll_base).double(), "nll_other": torch.cat(nll_other).double()}  # fmt: skip


def summarize(parts: list[dict[str, torch.Tensor]]) -> dict[str, float]:
    joined = {key: torch.cat([p[key] for p in parts]) for key in parts[0]}
    return {
        "positions": int(joined["kl"].numel()),
        "kl_mean": float(joined["kl"].mean()),
        "kl_p99": float(joined["kl"].quantile(0.99)),
        "top1": float(joined["top1"].mean()),
        "nll_delta": float(joined["nll_other"].mean() - joined["nll_base"].mean()),
        # standard error of the paired mean difference; positions within a sequence are
        # correlated, so this understates the true uncertainty somewhat
        "nll_delta_se": float(
            (joined["nll_other"] - joined["nll_base"]).std() / joined["kl"].numel() ** 0.5
        ),
    }


def static_hit_rate(prior: torch.Tensor, lookups: torch.Tensor, slots: int) -> float:
    """Share of `lookups` [layers, experts] served by the `slots` records most frequent in
    `prior`, ties broken by record index."""
    order = torch.argsort(prior.flatten().double(), descending=True, stable=True)
    return float(lookups.flatten()[order[:slots]].sum() / lookups.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", nargs="*", type=Path, default=[])
    parser.add_argument("--text-tokens", type=int, default=2048)
    parser.add_argument("--long", nargs="*", type=Path, default=[])
    parser.add_argument(
        "--chat", nargs=2, action="append", type=Path, default=[], metavar=("PROMPT", "SEQUENCE")
    )
    parser.add_argument("--variants", nargs="*", choices=sorted(VARIANTS), default=sorted(VARIANTS))
    parser.add_argument(
        "--prior", nargs="*", type=Path, default=[], help=".pt files holding route_counts"
    )
    parser.add_argument(
        "--slots", nargs="*", type=int, default=[], help="main-bank VRAM records to evaluate"
    )
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = Checkpoint(args.checkpoint)
    panels = build_panels(args)

    baseline: dict[str, torch.Tensor] = {}
    counts: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        trunk = Trunk(checkpoint, _SERVED, device)
        head = trunk.head()
        for panel in panels:
            outputs = trunk.forward(panel.tokens)
            baseline[panel.name] = outputs.hidden.cpu()
            counts[panel.name] = outputs.route_counts.cpu()
        torch.save({"route_counts": counts}, args.out / "oracle-a-routes.pt")

        results: dict[str, dict] = {}
        for name in args.variants:
            trunk = Trunk(checkpoint, VARIANTS[name], device)
            per_panel = {}
            parts = []
            for panel in panels:
                part = compare(
                    baseline[panel.name], trunk.forward(panel.tokens).hidden, panel, head
                )
                per_panel[panel.name] = summarize([part])
                parts.append(part)
            results[name] = {"all": summarize(parts), "panels": per_panel}
            print(name, json.dumps(results[name]["all"]), flush=True)

    report: dict[str, object] = {"variants": results}
    if args.prior and args.slots:
        prior = sum(torch.load(path)["route_counts"].double() for path in args.prior)
        report["static_hit_rate"] = {
            panel: {str(slots): static_hit_rate(prior, lookups, slots) for slots in args.slots}
            for panel, lookups in counts.items()
        }
        print(json.dumps(report["static_hit_rate"], indent=1))
    (args.out / "format-study.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
