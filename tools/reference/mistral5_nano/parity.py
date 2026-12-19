"""Teacher-forced parity of the reference trunk against llama.cpp's saved log-probabilities.

`llama-perplexity --kl-divergence-base FILE` stores the tokens it evaluated and, for the second
half of every n_ctx chunk, each position's full log-probability row (quantized to 16 bits over the
top 16 nats). This tool runs the reference trunk on exactly those tokens, with the chunk's first
token replaced by BOS as llama-perplexity does, and reports per-position KL(llama || reference),
top-1 agreement and both perplexities. See README.md for the commands.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import Checkpoint
from .model import Profile, Trunk

BOS_ID = 1  # `<s>` (spec Section 9)
_LLAMA_FLOOR = -16.0  # llama-perplexity's KL sums only base log-probabilities above this
_PROFILES = {"oracle-b": Profile(), "oracle-a": Profile.served()}


def read_llama_logits(path: Path):
    """Tokens I32 [chunks, n_ctx], vocabulary size, first scored position, and the uint16 records
    [chunks, n_ctx - 1 - first, 2*ceil(V/2) + 4] of llama-perplexity's logits file."""
    with path.open("rb") as stream:
        if stream.read(8) != b"_logits_":
            raise ValueError(f"{path} is not a llama-perplexity logits file")
        n_ctx, n_vocab, n_chunk = struct.unpack("<iii", stream.read(12))
        tokens = np.frombuffer(stream.read(4 * n_ctx * n_chunk), dtype=np.int32).reshape(
            n_chunk, n_ctx
        )
        offset = stream.tell()
    first = n_ctx // 2
    record = 2 * ((n_vocab + 1) // 2) + 4
    records = np.memmap(path, dtype=np.uint16, mode="r", offset=offset,
                        shape=(n_chunk, n_ctx - 1 - first, record))  # fmt: skip
    return tokens, n_vocab, first, records


def decode_llama_rows(rows: np.ndarray, n_vocab: int, device: torch.device) -> torch.Tensor:
    """FP32 log-probabilities [m, V] from llama-perplexity records [m, record].

    Each record starts with two FP32 values (the scale and the log-probability of code 0), then
    one code per token: log p = min + scale * code. Logits more than 16 below the maximum share
    code 0, so their decoded values overstate the tail; consumers follow llama-perplexity and
    count only entries above _LLAMA_FLOOR, without renormalizing.
    """
    header = np.ascontiguousarray(rows[:, :4]).view(np.float32)  # [m, 2]
    codes = torch.from_numpy(np.ascontiguousarray(rows[:, 4 : 4 + n_vocab]).astype(np.float32)).to(
        device
    )
    scale = torch.from_numpy(header[:, 0:1].copy()).to(device)
    minimum = torch.from_numpy(header[:, 1:2].copy()).to(device)
    return minimum + scale * codes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--llama-logits", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(_PROFILES), default="oracle-b")
    parser.add_argument(
        "--out", type=Path, required=True, help="directory for hidden states and JSON"
    )
    parser.add_argument("--rows-per-step", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)

    tokens, n_vocab, first, records = read_llama_logits(args.llama_logits)
    inputs = torch.from_numpy(tokens.astype(np.int64))
    inputs[:, 0] = BOS_ID

    checkpoint = Checkpoint(args.checkpoint)
    trunk = Trunk(checkpoint, _PROFILES[args.profile], device)
    if trunk.vocab != n_vocab:
        raise ValueError(
            f"vocabulary {n_vocab} in the logits file, {trunk.vocab} in the checkpoint"
        )

    started = time.time()
    with torch.no_grad():
        outputs = trunk.forward(inputs)
        forward_seconds = time.time() - started
        torch.save({"hidden": outputs.hidden.cpu(), "route_counts": outputs.route_counts.cpu(),
                    "tokens": inputs}, args.out / f"{args.profile}.pt")  # fmt: skip

        head = trunk.head()
        kl, top1, nll_ref, nll_llama = [], [], [], []
        for chunk in range(tokens.shape[0]):
            scored = records.shape[1]
            for start in range(0, scored, args.rows_per_step):
                stop = min(start + args.rows_per_step, scored)
                positions = torch.arange(first + start, first + stop)
                reference = torch.log_softmax(outputs.hidden[chunk, positions] @ head.T, dim=-1)
                llama = decode_llama_rows(records[chunk, start:stop], n_vocab, device)
                targets = inputs[chunk, positions + 1].to(device)
                terms = llama.exp() * (llama - reference)
                kl.append(terms.where(llama > _LLAMA_FLOOR, 0.0).sum(dim=-1).cpu())
                top1.append((llama.argmax(dim=-1) == reference.argmax(dim=-1)).cpu())
                nll_ref.append(-reference.gather(-1, targets[:, None]).squeeze(-1).cpu())
                nll_llama.append(-llama.gather(-1, targets[:, None]).squeeze(-1).cpu())

    kl_all = torch.cat(kl).double()
    summary = {
        "profile": args.profile,
        "llama_logits": str(args.llama_logits),
        "chunks": int(tokens.shape[0]),
        "n_ctx": int(tokens.shape[1]),
        "scored_positions": int(kl_all.numel()),
        "kl_mean": float(kl_all.mean()),
        "kl_p99": float(kl_all.quantile(0.99)),
        "kl_max": float(kl_all.max()),
        "top1_agreement": float(torch.cat(top1).double().mean()),
        "ppl_reference": float(torch.cat(nll_ref).double().mean().exp()),
        "ppl_llama": float(torch.cat(nll_llama).double().mean().exp()),
        "forward_seconds": round(forward_seconds, 1),
        "block_streams_rms": outputs.block_streams_rms,
    }
    (args.out / f"{args.profile}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "block_streams_rms"}, indent=2))


if __name__ == "__main__":
    main()
