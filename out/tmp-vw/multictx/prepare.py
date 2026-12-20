"""Create the private multi-context screen root and copy the context requests into it.

usage: prepare.py [ROOT]   (default: PRIVATE/multictx-<UTC time>)
Prints the root path and counts only.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c


def main():
    os.umask(0o077)
    root = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else (c.PRIVATE / time.strftime("multictx-%Y%m%dT%H%MZ", time.gmtime()))
    )
    c.private_dir(root.parent)
    if root.exists():
        raise SystemExit("root exists")
    root = c.private_dir(root, create=True)
    c.private_dir(root / "contexts", create=True)
    manifest = []
    for index, (key, source, fixture, listed_tokens) in enumerate(c.CONTEXTS):
        raw = json.loads(source.read_bytes())
        request = raw[fixture]["request"] if fixture is not None else raw
        expected = raw[fixture]["prompt_tokens"] if fixture is not None else listed_tokens
        last = request["messages"][-1]["role"]
        if last != "tool" or not request.get("tools"):
            raise SystemExit(f"context {index} is not a tool-result decision point")
        data = json.dumps(request, separators=(",", ":")).encode()
        c.write_private(c.ctx_path(root, c.safe_key(key)), data)
        manifest.append(
            dict(
                index=index,
                key=key,
                source=str(source),
                fixture=fixture,
                sha256=hashlib.sha256(data).hexdigest(),
                messages=len(request["messages"]),
                tools=len(request["tools"]),
                reasoning_effort=request.get("reasoning_effort"),
                enable_thinking=request.get("enable_thinking"),
                expected_prompt_tokens=expected,
                seeds=[c.seed(index, k) for k in range(c.SEEDS_PER_CONTEXT)],
                warmup_seed=c.warmup_seed(index),
            )
        )
    c.write_private(
        root / "manifest.json",
        json.dumps(dict(cap=c.CAP, width=c.WIDTH, contexts=manifest), indent=1).encode(),
    )
    print(root)
    print("contexts", len(manifest), "rows/arm", len(manifest) * c.SEEDS_PER_CONTEXT)


if __name__ == "__main__":
    main()
