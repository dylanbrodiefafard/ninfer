"""Write the Engram hash fixture: rows of engram.py `hash_rows` (the exact integer oracle) for
token sequences with and without history, under the GGUF's real hash constants. The fixture keeps
only the token_map entries the sequences use.

    python3 -m tools.reference.deepseek_v4_1_flash.make_engram_fixture \
        --gguf-dir /home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf \
        --out tests/fixtures/deepseek_v4_1_flash/engram_hash.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .engram import PAD_TOKEN_ID, EngramConstants, hash_rows
from .gguf_read import GGUFModel, coder_shards


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gguf-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    consts = EngramConstants.from_gguf_metadata(GGUFModel(coder_shards(args.gguf_dir)).metadata)
    rng = np.random.default_rng(20261129)
    # The sequence start, the pad id itself, the vocabulary edges and random ids.
    tokens = [0, 2, 1, 129279, 7, 7, 7, *rng.integers(0, 129280, size=25).tolist()]
    cases = [{"history": [], "tokens": tokens}]
    for split in (1, 2, 3, 20):
        cases.append({"history": tokens[:split], "tokens": tokens[split:]})
    for case in cases:
        case["rows"] = hash_rows(consts, case["tokens"], case["history"]).reshape(-1).tolist()
    assert consts.pad_id == consts.token_map[PAD_TOKEN_ID]
    used = sorted({PAD_TOKEN_ID, *tokens})
    payload = {
        "source": "tools/reference/deepseek_v4_1_flash/engram.py hash_rows, GGUF constants",
        "pad_token_id": PAD_TOKEN_ID,
        "pad_compressed_id": int(consts.pad_id),
        "token_map": {str(t): int(consts.token_map[t]) for t in used},
        "multipliers": consts.multipliers.tolist(),
        "head_sizes": consts.primes.tolist(),
        "head_offsets": consts.offsets.tolist(),
        "cases": cases,
    }
    args.out.write_text(json.dumps(payload, indent=1) + "\n")


if __name__ == "__main__":
    main()
