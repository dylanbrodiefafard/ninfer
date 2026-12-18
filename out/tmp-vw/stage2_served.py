"""Collect exact numeric output from a local Stage 2 cal1 parity server."""

import argparse
import json
import math
import struct
from collections import defaultdict
from urllib.request import Request, urlopen


def vocabulary(path):
    from tools.artifact.container import Artifact

    with Artifact.open(path) as artifact:
        return json.loads(bytes(artifact.payload("frontend/bpe_vocabulary.json")))


def ids_by_bytes(vocab):
    # Invert the GPT-2 byte-level spellings for normal tokens; added tokens are literal UTF-8.
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escaped = iter(range(256, 256 + 256 - len(direct)))
    alphabet = {chr(b if b in direct else next(escaped)): b for b in range(256)}
    ids = defaultdict(list)
    for i, (token, kind) in enumerate(zip(vocab["tokens"], vocab["token_types"], strict=True)):
        raw = bytes(alphabet[c] for c in token) if kind == 1 else token.encode()
        ids[raw].append(i)
    return ids


def numeric_entries(entries, ids, case):
    out = []
    for entry in entries:
        token_ids = ids.get(bytes(entry["bytes"]), ())
        if len(token_ids) != 1:
            raise ValueError(f"case {case}: served token bytes do not identify a unique ID")
        logprob = entry["logprob"]
        if not math.isfinite(logprob):
            raise ValueError(f"case {case}: nonfinite logprob")
        out.append([token_ids[0], struct.pack(">d", logprob).hex()])
    return out


def collect(port, ids):
    for case, repetitions in enumerate((8, 2700)):
        prompt = "def f(x): return x + 3\n" * repetitions
        prompt += "Write a complete Python module of number theory implementations, with tests."
        body = {
            "model": "deepseek",
            "messages": [{"role": "user", "content": prompt}],
            "seed": 5371 + case,
            "temperature": 0,
            "max_tokens": 96,
            "stream": False,
            "logprobs": True,
            "enable_thinking": False,
            "ninfer": {"cache_write": False},
        }
        request = Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=600) as response:
            result = json.load(response)
        (choice,) = result["choices"]
        entries = choice["logprobs"]
        if not entries["content"] or entries["reasoning_content"]:
            raise ValueError(f"case {case}: expected nonempty content-only token logprobs")
        yield {
            "case": case,
            "seed": body["seed"],
            "prompt_tokens": result["usage"]["prompt_tokens"],
            "completion_tokens": result["usage"]["completion_tokens"],
            "finish_reason": choice["finish_reason"],
            "content": numeric_entries(entries["content"], ids, case),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("production_artifact")
    parser.add_argument("superset_artifact")
    args = parser.parse_args()
    vocab = vocabulary(args.production_artifact)
    if vocab != vocabulary(args.superset_artifact):
        raise SystemExit("artifact vocabularies differ")
    print(json.dumps(list(collect(args.port, ids_by_bytes(vocab)))))


if __name__ == "__main__":
    main()
