"""Observe completed numeric replay receipts without touching private request data."""

import json
from re import fullmatch


def receipt_progress(root):
    seen = set()

    def poll():
        advanced = False
        for stage, samples in (("preflight", 1), ("gate", 100)):
            directory = root / stage
            if not directory.is_dir():
                continue
            first = (875 << 24) + int(stage == "gate")
            for path in directory.iterdir():
                match = fullmatch(r"(cal1|candidate)-(\d+)\.json", path.name)
                if not match or path in seen:
                    continue
                seed = int(match[2])
                if not first <= seed < first + samples:
                    continue
                # The unchanged client writes create-only, not by rename. Require the final
                # newline as well as parseable JSON so a partially written file cannot count.
                raw = path.read_bytes()
                if not raw.endswith(b"\n") or json.loads(raw)["seed"] != seed:
                    continue
                seen.add(path)
                advanced = True
        return advanced

    return poll
