"""The MXFP8 output head against the BF16 one on identical final hidden states of public texts.

Two heads of one trunk differ only in the last projection, so both are applied here to the same
hidden states, which the parity driver writes once (`tools/parity/mistral5_nano/README.md`). The
model's sensitivity to rounding then cancels and a small loss becomes visible. The projection is
PyTorch's FP32 product with weights decoded by this file, independent of the engine's kernels, and
is itself checked against FP64 on a sample. The rule that decides is in
`docs/maintainer/mistral5-nano-artifact.md`, Section 9.

    python3 -m tools.reference.mistral5_nano.head_study panel --tekken $CK/tekken.json \\
      --books DIR/pg*.txt --cpython DIR/Python-3.13.1.tgz --out DIR/panel.i32
    # the parity driver, twice: --sequence-length 512, with --chunk 512 and with --chunk 256
    python3 -m tools.reference.mistral5_nano.head_study score --artifact NANO.ninfer \\
      --panel DIR/panel.i32 --hidden DIR/chunk512/hidden.bf16 --control DIR/chunk256/hidden.bf16 \\
      --out DIR/head-study.json

`panel` takes 128 windows of 512 tokens from each of four domains: books (Project Gutenberg), and
documentation, Python and C from the CPython source archive. `score` compares, at every position
from the 32nd of a window on, the engine's logits (one BF16 rounding of the exact sum):

- `head8`: the MXFP8 head against the BF16 head, both on `--hidden`;
- `control`: the BF16 head on `--control` against the same on `--hidden`, the same model with
  other rounding on the way;
- `rounding`: the BF16 head's logits without their BF16 rounding against those with it.

- `top<N>` for every N of `--rescore`: the MXFP8 head's logits, of which the N largest per position
  are replaced by the BF16 head's. Ties at the N-th place are cut arbitrarily. Two more figures tell
  why it wins or loses: the BF16 head's probability outside the N, and how often the text's next token
  lies there. The rule applies to each N.

- `above<M>` for every M of `--rescore-above`: the same with the engine's rule, which has no ties to
  cut: the BF16 head replaces every logit greater than the (M + 1)-th largest, at most M per
  position.

The MXFP8 head is encoded here from the BF16 one by the converter's rule, as the engine does.

Log probabilities are natural logarithms. Intervals resample whole windows within each domain. Sixteen
windows come from each book, so the interval of that domain is somewhat too narrow.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import tarfile
import time
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from tools.artifact.container import Artifact, TensorObject
from tools.artifact.layouts import decode_direct
from tools.convert.mistral5_nano import mxfp8

DOMAINS = ("books", "documentation", "python", "c")
WINDOWS = 128  # per domain
LENGTH = 512
FIRST_SCORED = 31  # the column that predicts token 32
HIDDEN = 3072
VOCAB = 262144
SPECIAL = 1000  # the first token ids are Tekken's special tokens
BOS = 1
_BOOTSTRAPS = 10_000
_FP64_ROWS = 4096
_FP32_PRODUCT_ERROR_BELOW = 1e-3  # of a logit, against FP64; far below its BF16 rounding
_HEAD = "text/output_head"

# The rule, fixed on 2026-12-23 before any hidden state was computed.
NLL_LOSS_BELOW = 0.001  # upper end of the 95% interval, all domains together
DOMAIN_NLL_LOSS_BELOW = 0.002  # lower end of each domain's 95% interval
MEAN_CHANGE_BELOW = 0.040  # mean |change| of the next token's log probability
TOP1_CHANGES_BELOW = 0.02  # share of positions with another most likely token
TOP1_RIGHT_LOSS_BELOW = 0.002  # upper end of the 95% interval of the loss in top-1 accuracy


class Tekken:
    """Byte-pair encoding of plain text with a `tekken.json`, without special tokens."""

    def __init__(self, path: Path) -> None:
        import regex  # Unicode classes of the split pattern; only `panel` needs it.

        source = json.loads(path.read_text(encoding="utf-8"))
        config = source["config"]
        self._specials = config["default_num_special_tokens"]
        count = config["default_vocab_size"] - self._specials
        self._ranks = {
            base64.b64decode(item["token_bytes"]): item["rank"] for item in source["vocab"][:count]
        }
        self._pattern = regex.compile(config["pattern"])

    def encode(self, text: str) -> list[int]:
        return [
            self._specials + rank
            for piece in self._pattern.findall(text)
            for rank in self._merge(piece.encode())
        ]

    def _merge(self, piece: bytes) -> list[int]:
        if piece in self._ranks:
            return [self._ranks[piece]]
        parts = [piece[i : i + 1] for i in range(len(piece))]
        while True:
            pairs = [(self._ranks.get(a + b), i) for i, (a, b) in enumerate(pairwise(parts))]
            known = [pair for pair in pairs if pair[0] is not None]
            if not known:
                return [self._ranks[part] for part in parts]
            _, at = min(known)
            parts[at : at + 2] = [parts[at] + parts[at + 1]]


def _window(tokenizer: Tekken, text: str, begin: int) -> list[int] | None:
    """BOS and the tokens from the first whole line at or after `begin`, or None if too few."""

    start = text.find("\n", begin) + 1
    tokens = [BOS, *tokenizer.encode(text[start : start + 16 * LENGTH])][:LENGTH]
    return tokens if start > 0 and len(tokens) == LENGTH else None


def _book_windows(tokenizer: Tekken, books: list[Path]) -> Iterator[list[int]]:
    each, rest = divmod(WINDOWS, len(books))
    if rest:
        raise ValueError(f"{WINDOWS} windows do not divide among {len(books)} books")
    for path in sorted(books):
        text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        # The licence and the contents stay outside.
        first, last = len(text) // 10, len(text) * 9 // 10
        for index in range(each):
            window = _window(tokenizer, text, first + (last - first) * index // each)
            if window is None:
                raise ValueError(f"{path.name} is too short")
            yield window


def _archive_windows(tokenizer: Tekken, archive: Path) -> dict[str, list[list[int]]]:
    """One window each of files drawn by the hash of their names."""

    wanted = {("Doc", ".rst"): "documentation", ("Lib", ".py"): "python"}
    wanted |= {(folder, ".c"): "c" for folder in ("Modules", "Objects", "Python")}
    # Tables and generated data.
    skipped = ("/Lib/test/", "/encodings/", "/pydoc_data/", "/_hacl/", "/cjkcodecs/", "/clinic/")
    texts: dict[str, dict[str, str]] = {domain: {} for domain in DOMAINS[1:]}
    with tarfile.open(archive) as files:
        for member in files:
            path = Path(member.name)
            domain = wanted.get((path.parts[1] if len(path.parts) > 1 else "", path.suffix))
            if domain is None or not member.isfile() or member.size < 6000:
                continue
            if any(part in member.name for part in skipped):
                continue
            content = files.extractfile(member)
            assert content is not None
            texts[domain][member.name] = content.read().decode("utf-8", errors="strict")
    chosen: dict[str, list[list[int]]] = {}
    for domain, by_name in texts.items():
        windows: list[list[int]] = []
        for name in sorted(by_name, key=lambda n: hashlib.sha256(n.encode()).digest()):
            window = _window(tokenizer, by_name[name], len(by_name[name]) // 4)
            if window is not None:
                windows.append(window)
            if len(windows) == WINDOWS:
                break
        if len(windows) != WINDOWS:
            raise ValueError(f"{domain}: only {len(windows)} windows")
        chosen[domain] = windows
    return chosen


def panel(args: argparse.Namespace) -> None:
    tokenizer = Tekken(args.tekken)
    windows = {
        "books": list(_book_windows(tokenizer, args.books)),
        **_archive_windows(tokenizer, args.cpython),
    }
    tokens = np.asarray([window for domain in DOMAINS for window in windows[domain]], dtype="<i4")
    tokens.tofile(args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"{tokens.shape[0]} windows of {tokens.shape[1]} tokens -> {args.out}, SHA-256 {digest}")


def _e4m3_values() -> torch.Tensor:
    """The FP32 value of every E4M3FN byte, from its fields."""

    values = []
    for byte in range(256):
        exponent, fraction = (byte >> 3) & 15, byte & 7
        magnitude = (
            fraction * 2.0**-9 if exponent == 0 else (1 + fraction / 8) * 2.0 ** (exponent - 7)
        )
        if byte & 0x7F == 0x7F:
            magnitude = float("nan")
        values.append(-magnitude if byte & 0x80 else magnitude)
    return torch.tensor(values, dtype=torch.float32)


def load_heads(artifact: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 [VOCAB,HIDDEN] BF16 head of `artifact`, and the same matrix in MXFP8."""

    with Artifact(artifact) as source:
        obj = source.find(_HEAD)
        assert isinstance(obj, TensorObject)
        if obj.format != "BF16":
            raise ValueError(f"{artifact} has no BF16 output head")
        exact = decode_direct(bytes(source.payload(obj)), "BF16", (VOCAB, HIDDEN))
    codes, scales = mxfp8.encode(exact, None, _HEAD)
    decoded = _e4m3_values()[codes.int()].reshape(VOCAB, HIDDEN // 32, 32)
    decoded *= torch.exp2(scales.float() - 127).unsqueeze(-1)
    return exact.float(), decoded.reshape(VOCAB, HIDDEN)


def load_hidden(path: Path, windows: int) -> torch.Tensor:
    raw = np.fromfile(path, dtype=np.uint16)
    if raw.size != windows * LENGTH * HIDDEN:
        raise ValueError(f"{path} holds {raw.size} values, not {windows}x{LENGTH}x{HIDDEN}")
    return torch.from_numpy(raw).view(torch.bfloat16).reshape(windows, LENGTH, HIDDEN)


def check_fp64(hidden: torch.Tensor, heads: tuple[torch.Tensor, torch.Tensor]) -> dict[str, float]:
    """The FP32 products against FP64 ones on 32 columns and every 64th row, and the MXFP8 head's
    error in the logits as FP64 has it. Raises RuntimeError if the FP32 products are off."""

    columns = hidden[:: max(1, hidden.shape[0] // 32), LENGTH // 2].double()
    rows = torch.arange(0, VOCAB, VOCAB // _FP64_ROWS)
    exact, eight = (columns.cpu() @ head[rows.to(head.device)].cpu().double().T for head in heads)
    fp32 = (columns.float().to(heads[0].device) @ heads[0][rows.to(heads[0].device)].T).cpu()
    product_error = float((fp32.double() - exact).abs().max())
    if not product_error < _FP32_PRODUCT_ERROR_BELOW:
        raise RuntimeError(f"the FP32 product differs from FP64 by {product_error}")
    return {
        "fp32_product_max_error": product_error,
        "logit_rms": float(exact.square().mean().sqrt()),
        "head8_logit_error_rms": float((eight - exact).square().mean().sqrt()),
        "head8_logit_error_max": float((eight - exact).abs().max()),
        "bf16_rounding_error_rms": float(
            (exact.bfloat16().double() - exact).square().mean().sqrt()
        ),
    }


def _served(logits: torch.Tensor) -> torch.Tensor:
    """Log probabilities as the engine has them: from logits rounded once to BF16."""

    return torch.log_softmax(logits.bfloat16().float(), dim=-1)


def chosen_tokens(logits: torch.Tensor, name: str) -> torch.Tensor:
    """The tokens [positions, VOCAB] that `top<N>` or `above<M>` takes from the BF16 head."""

    if name.startswith("top"):
        order = logits.topk(int(name[3:]), dim=-1).indices
        return torch.zeros_like(logits, dtype=torch.bool).scatter(1, order, True)
    return logits > logits.topk(int(name[5:]) + 1, dim=-1).values[:, -1:]


def _outside(
    name: str, base: torch.Tensor, chosen: torch.Tensor, targets: torch.Tensor
) -> dict[str, torch.Tensor]:
    """What the mask `chosen` [positions, VOCAB] leaves out, and how many it takes."""

    inside = (base.exp().double() * chosen).sum(-1)
    return {
        f"{name}/outside_mass": (1 - inside).cpu(),
        f"{name}/target_outside": (~chosen.gather(1, targets[:, None]).squeeze(-1)).double().cpu(),
        f"{name}/chosen": chosen.sum(-1).double().cpu(),
    }


def _compare(
    name: str, base: torch.Tensor, other: torch.Tensor, targets: torch.Tensor
) -> dict[str, torch.Tensor]:
    before, after = (x.gather(-1, targets[:, None]).squeeze(-1) for x in (base, other))
    top_before, top_after = base.argmax(-1), other.argmax(-1)
    values = {
        "loss": before - after,
        "kl": (base.exp() * (base - other)).sum(-1),
        "top1_changed": (top_before != top_after).float(),
        "top1_right_loss": (top_before == targets).float() - (top_after == targets).float(),
        # A change to or from a special token: a turn's end, a tool call, the close of reasoning.
        "special_top1_changed": (
            (top_before != top_after) & ((top_before < SPECIAL) | (top_after < SPECIAL))
        ).float(),
        "special_mass_change": (
            other[:, :SPECIAL].exp().sum(-1) - base[:, :SPECIAL].exp().sum(-1)
        ).abs(),
    }
    return {f"{name}/{key}": value.double().cpu() for key, value in values.items()}


def _interval(windows: torch.Tensor, generator: torch.Generator) -> list[float]:
    """The 95% interval of the mean of [domains, WINDOWS] window means, windows resampled within
    each domain."""

    means = torch.zeros(_BOOTSTRAPS, dtype=torch.float64)
    for domain in windows:
        picks = torch.randint(WINDOWS, (_BOOTSTRAPS, WINDOWS), generator=generator)
        means += domain[picks].mean(-1) / windows.shape[0]
    return [float(means.quantile(0.025)), float(means.quantile(0.975))]


def summarize(values: dict[str, torch.Tensor]) -> dict[str, dict[str, object]]:
    """Means, intervals and domain figures of the [windows, positions] values of each comparison."""

    generator = torch.Generator().manual_seed(20261223)
    summary: dict[str, dict[str, object]] = {}
    for key, value in values.items():
        name, measure = key.split("/")
        by_domain = value.reshape(len(DOMAINS), WINDOWS, -1)
        window_means = by_domain.mean(-1)
        cell: dict[str, object] = {
            "mean": float(value.mean()),
            "interval": _interval(window_means, generator),
            "domains": {
                domain: {
                    "mean": float(window_means[i].mean()),
                    "interval": _interval(window_means[i : i + 1], generator),
                }
                for i, domain in enumerate(DOMAINS)
            },
        }
        if measure == "loss":
            change = value.abs().flatten()
            cell |= {
                "mean_absolute": float(change.mean()),
                "p99_absolute": float(torch.from_numpy(np.quantile(change.numpy(), [0.99]))[0]),
                "max_absolute": float(change.max()),
            }
        summary.setdefault(name, {})[measure] = cell
    return summary


def verdict(head8: dict[str, dict[str, object]]) -> dict[str, bool]:
    """Every condition of the rule; the head passes only if all hold."""

    loss = head8["loss"]
    return {
        "nll_loss": loss["interval"][1] < NLL_LOSS_BELOW,
        "nll_loss_of_each_domain": all(
            domain["interval"][0] < DOMAIN_NLL_LOSS_BELOW for domain in loss["domains"].values()
        ),
        "mean_change": loss["mean_absolute"] < MEAN_CHANGE_BELOW,
        "top1_changes": head8["top1_changed"]["mean"] < TOP1_CHANGES_BELOW,
        "top1_right_loss": head8["top1_right_loss"]["interval"][1] < TOP1_RIGHT_LOSS_BELOW,
    }


def score(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    windows = len(DOMAINS) * WINDOWS
    tokens = torch.from_numpy(np.fromfile(args.panel, dtype="<i4").astype(np.int64))
    tokens = tokens.reshape(windows, LENGTH)
    hidden = load_hidden(args.hidden, windows)
    control = load_hidden(args.control, windows)
    exact, eight = (head.to(device) for head in load_heads(args.artifact))
    started = time.perf_counter()
    report: dict[str, object] = {"fp64_check": check_fp64(hidden, (exact, eight))}
    print(json.dumps(report), flush=True)

    rules = [f"top{n}" for n in args.rescore] + [f"above{m}" for m in args.rescore_above]
    parts: dict[str, list[torch.Tensor]] = {}
    for window in range(windows):
        mine, other = (
            states[window, FIRST_SCORED : LENGTH - 1].to(device).float()
            for states in (hidden, control)
        )
        targets = tokens[window, FIRST_SCORED + 1 :].to(device)
        logits = mine @ exact.T
        base = _served(logits)
        # The engine selects from the logits it has, those rounded to BF16.
        logits8 = (mine @ eight.T).bfloat16().float()
        compared = [
            ("head8", _served(logits8)),
            ("control", _served(other @ exact.T)),
            ("rounding", torch.log_softmax(logits, dim=-1)),
        ]
        cells = {"base/nll": -base.gather(-1, targets[:, None]).squeeze(-1).double().cpu()}
        for name, log_probabilities in compared:
            cells |= _compare(name, base, log_probabilities, targets)
        for name in rules:
            chosen = chosen_tokens(logits8, name)
            mixed = torch.where(chosen, logits, logits8)
            cells |= _compare(name, base, _served(mixed), targets)
            cells |= _outside(name, base, chosen, targets)
        for key, value in cells.items():
            parts.setdefault(key, []).append(value)
        if (window + 1) % 32 == 0:
            print(
                f"{window + 1}/{windows} windows, {time.perf_counter() - started:.0f} s", flush=True
            )

    summary = summarize({key: torch.stack(value) for key, value in parts.items()})
    conditions = verdict(summary["head8"])
    rescoring = {name: verdict(summary[name]) for name in rules}
    report |= {
        "positions": windows * (LENGTH - 1 - FIRST_SCORED),
        "panel_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
        "comparisons": summary,
        "conditions": conditions,
        "passed": all(conditions.values()),
        "rescored": {
            name: {"conditions": held, "passed": all(held.values())}
            for name, held in rescoring.items()
        },
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"base NLL {summary['base']['nll']['mean']:.4f}")
    for name in ("head8", "control", "rounding", *rescoring):
        cell = summary[name]
        loss = cell["loss"]
        low, high = loss["interval"]
        print(
            f"{name:9} loss {loss['mean']:+.5f} [{low:+.5f}, {high:+.5f}]  mean |change| "
            f"{loss['mean_absolute']:.4f} p99 {loss['p99_absolute']:.3f} max {loss['max_absolute']:.2f}"
            f"  KL {cell['kl']['mean']:.6f}  other top-1 {100 * cell['top1_changed']['mean']:.2f}%"
            f"  special {100 * cell['special_top1_changed']['mean']:.3f}%"
        )
    print(f"head8 {'PASSED' if report['passed'] else 'FAILED'}: {conditions}")
    for name, held in rescoring.items():
        outside, target = (
            100 * summary[name][key]["mean"] for key in ("outside_mass", "target_outside")
        )
        failed = [condition for condition, kept in held.items() if not kept]
        print(
            f"{name:9} {'FAILED: ' + ', '.join(failed) if failed else 'PASSED'}  probability outside "
            f"{outside:.3f}%, next token outside {target:.3f}%, "
            f"{summary[name]['chosen']['mean']:.0f} tokens per position"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("panel", help="write the token panel")
    make.add_argument("--tekken", type=Path, required=True, help="the checkpoint's tekken.json")
    make.add_argument(
        "--books", type=Path, nargs="+", required=True, help="Project Gutenberg texts"
    )
    make.add_argument("--cpython", type=Path, required=True, help="CPython source archive")
    make.add_argument("--out", type=Path, required=True)
    make.set_defaults(run=panel)
    compare = commands.add_parser("score", help="compare the heads and apply the rule")
    compare.add_argument("--artifact", type=Path, required=True, help="artifact with the BF16 head")
    compare.add_argument("--panel", type=Path, required=True)
    compare.add_argument("--hidden", type=Path, required=True)
    compare.add_argument("--control", type=Path, required=True)
    compare.add_argument("--out", type=Path, required=True)
    compare.add_argument(
        "--rescore",
        type=int,
        nargs="*",
        default=[],
        metavar="N",
        help="also judge the MXFP8 head with its N best logits taken from the BF16 head",
    )
    compare.add_argument(
        "--rescore-above",
        type=int,
        nargs="*",
        default=[],
        metavar="M",
        help="the same with every logit greater than the (M + 1)-th largest: the engine's rule",
    )
    compare.add_argument("--device", default="cpu")
    compare.add_argument("--threads", type=int, default=8)
    compare.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
