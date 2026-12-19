"""Generation agreement and teacher-forced MTP acceptance on greedy continuations.

Each input is a prompt and a greedy continuation of it (token files of I32). The reference trunk
runs teacher-forced over the whole sequence; its argmax at every generated position is compared
with the continuation (generation sanity: on a greedy chain produced by an independent
implementation, the reference should agree at nearly every step). The MTP drafter then drafts
from every generated base position, and a draft counts as accepted while it equals the next token
of the chain and the reference's own greedy prediction agrees with that token, so the accepted
length is that of greedy speculative decoding of the reference on the same sequence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .checkpoint import Checkpoint
from .model import MtpDrafter, Profile, Trunk

_PROFILES = {"oracle-b": Profile(), "oracle-a": Profile.served()}
_DEPTH = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pair", nargs=2, action="append", type=Path, required=True,
                        metavar=("PROMPT", "SEQUENCE"), help="prompt and prompt+continuation token files")  # fmt: skip
    parser.add_argument("--profile", choices=sorted(_PROFILES), default="oracle-a")
    parser.add_argument("--mtp-kv", choices=("bf16", "fp8"), default="bf16",
                        help="MTP KV rows: BF16 (the served function) or FP8 G128 (NInfer's drafter)")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True, help="JSON result file")
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    trunk = Trunk(Checkpoint(args.checkpoint), _PROFILES[args.profile], device)
    drafters = {name: MtpDrafter(trunk, name, kv_fp8=args.mtp_kv == "fp8") for name in ("x0", "r1")}
    agree = steps = 0
    accepted = {name: [] for name in drafters}
    with torch.no_grad():
        head = trunk.head()
        for prompt_path, sequence_path in args.pair:
            prompt = np.fromfile(prompt_path, dtype=np.int32)
            tokens = torch.from_numpy(np.fromfile(sequence_path, dtype=np.int32).astype(np.int64))
            if not torch.equal(tokens[: len(prompt)], torch.from_numpy(prompt.astype(np.int64))):
                raise ValueError(f"{sequence_path} does not start with {prompt_path}")
            hidden = trunk.forward(tokens[None]).hidden[0]
            greedy = torch.cat(
                [(hidden[i : i + 256] @ head.T).argmax(-1) for i in range(0, len(tokens), 256)]
            ).cpu()
            generated = slice(
                len(prompt) - 1, len(tokens) - 1
            )  # positions whose next token was generated
            agree += int((greedy[generated] == tokens[1:][generated]).sum())
            steps += len(tokens) - len(prompt)
            # chain[s] says the reference itself would have produced token s+1
            chain = torch.cat((greedy[:-1] == tokens[1:], torch.zeros(1, dtype=torch.bool)))
            bases = range(len(prompt) - 1, len(tokens) - 1 - _DEPTH)
            for name, drafter in drafters.items():
                drafts = drafter.drafts(hidden, tokens.to(device), head, _DEPTH).cpu()
                for base in bases:
                    length = 0
                    while length < _DEPTH:
                        target = base + 2 + length
                        if drafts[length, base] != tokens[target] or not chain[target - 1]:
                            break
                        length += 1
                    accepted[name].append(length)
    result = {
        "profile": args.profile,
        "mtp_kv": args.mtp_kv,
        "generated_tokens": steps,
        "greedy_agreement": agree / steps,
    }
    for name, recorded in accepted.items():
        lengths = np.array(recorded)
        result[f"mtp_{name}"] = {
            "rounds": int(lengths.size),
            "mean_accepted": float(lengths.mean()),
            "tokens_per_round": float(1 + lengths.mean()),
            "accept_rate_by_depth": [
                float((lengths > i).sum() / max((lengths >= i).sum(), 1)) for i in range(_DEPTH)
            ],
        }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
