"""Scores the NInfer Mistral 5 Nano driver's teacher-forced hidden states against the S1 panels.

`tokens` writes the driver's input: the tokens of a llama-perplexity logits file with each chunk's
first token replaced by BOS, exactly as the S1 reference ran them. `score` reads the driver's
OUT/hidden.bf16, applies the artifact's BF16 output head in FP32 to every token (serving takes only each position's
best logits from it, which this comparison of the trunk leaves out) and reports,
over llama-perplexity's scored positions, KL(llama || NInfer) and top-1 agreement, and the same
against the S1 reference's saved hidden states (oracle A, the served function in PyTorch). See
README.md for the commands.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.artifact.container import Artifact
from tools.reference.mistral5_nano.parity import (
    _LLAMA_FLOOR,
    BOS_ID,
    decode_llama_rows,
    read_llama_logits,
)

_HIDDEN = 3072
_VOCAB = 262144


def write_tokens(args: argparse.Namespace) -> None:
    tokens, _, _, _ = read_llama_logits(args.llama_logits)
    tokens = tokens.copy()
    tokens[:, 0] = BOS_ID
    tokens.astype("<i4").tofile(args.out)
    print(f"{tokens.shape[0]} sequences of {tokens.shape[1]} tokens -> {args.out}")


def load_head(path: Path, device: torch.device) -> torch.Tensor:
    with Artifact(path) as artifact:
        payload = artifact.payload("text/output_head")
        head = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16)
        payload.release()
    return head.reshape(_VOCAB, _HIDDEN).to(device).float()


def score(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    tokens, n_vocab, first, records = read_llama_logits(args.llama_logits)
    chunks, n_ctx = tokens.shape
    raw = np.fromfile(args.hidden, dtype=np.uint16)
    if raw.size != chunks * n_ctx * _HIDDEN:
        raise ValueError(f"{args.hidden} holds {raw.size} values, not {chunks}x{n_ctx}x{_HIDDEN}")
    ours = torch.from_numpy(raw).view(torch.bfloat16).reshape(chunks, n_ctx, _HIDDEN)
    oracle = torch.load(args.oracle, map_location="cpu", mmap=True)["hidden"]
    head = load_head(args.artifact, device)

    kl_llama, top1_llama, kl_oracle, top1_oracle, hidden_rel = [], [], [], [], []
    for chunk in range(chunks):
        scored = records.shape[1]
        for start in range(0, scored, args.rows_per_step):
            stop = min(start + args.rows_per_step, scored)
            positions = torch.arange(first + start, first + stop)
            mine_h = ours[chunk, positions].to(device).float()
            ref_h = oracle[chunk, positions].to(device)
            # The BF16 head reads the BF16-rounded hidden state with FP32 accumulation.
            mine = torch.log_softmax(mine_h @ head.T, dim=-1)
            reference = torch.log_softmax(ref_h.bfloat16().float() @ head.T, dim=-1)
            llama = decode_llama_rows(records[chunk, start:stop], n_vocab, device)
            terms = llama.exp() * (llama - mine)
            kl_llama.append(terms.where(llama > _LLAMA_FLOOR, 0.0).sum(dim=-1).cpu())
            top1_llama.append((llama.argmax(dim=-1) == mine.argmax(dim=-1)).cpu())
            kl_oracle.append((reference.exp() * (reference - mine)).sum(dim=-1).cpu())
            top1_oracle.append((reference.argmax(dim=-1) == mine.argmax(dim=-1)).cpu())
            hidden_rel.append(
                ((mine_h - ref_h).norm(dim=-1) / ref_h.norm(dim=-1).clamp_min(1e-30)).cpu()
            )

    def stats(values: list[torch.Tensor]) -> dict[str, float]:
        v = torch.cat(values).double()
        return {"mean": float(v.mean()), "p99": float(v.quantile(0.99)), "max": float(v.max())}

    summary = {
        "hidden": str(args.hidden),
        "scored_positions": int(torch.cat(kl_llama).numel()),
        "kl_llama": stats(kl_llama),
        "top1_llama": float(torch.cat(top1_llama).double().mean()),
        "kl_oracle_a": stats(kl_oracle),
        "top1_oracle_a": float(torch.cat(top1_oracle).double().mean()),
        "hidden_relative_error_vs_oracle_a": stats(hidden_rel),
    }
    print(json.dumps(summary, indent=2))
    if args.json is not None:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    tokens = commands.add_parser("tokens", help="write the driver's token file")
    tokens.add_argument("--llama-logits", type=Path, required=True)
    tokens.add_argument("--out", type=Path, required=True)
    tokens.set_defaults(run=write_tokens)
    scoring = commands.add_parser("score", help="score the driver's hidden states")
    scoring.add_argument("--llama-logits", type=Path, required=True)
    scoring.add_argument("--oracle", type=Path, required=True, help="S1 oracle-a.pt")
    scoring.add_argument("--artifact", type=Path, required=True)
    scoring.add_argument("--hidden", type=Path, required=True)
    scoring.add_argument("--json", type=Path)
    scoring.add_argument("--rows-per-step", type=int, default=128)
    scoring.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
