"""CPU tests for the placement and decode accounting gates."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = runpy.run_path(str(HERE / "run_ab.py"))


def startup(arm):
    roles = HARNESS["ROLES"]
    totals = [0] * 6
    lines = []
    for row in (HERE / "baseline_inventory.txt").read_text(encoding="utf-8").splitlines():
        if row.startswith("#"):
            continue
        layer, *pairs = row.split()
        fields = " ".join(f"{role}={pair}B" for role, pair in zip(roles, pairs, strict=True))
        lines.append(f"deepseek expert owner layer={layer} {fields}")
        for i, value in enumerate(int(value) for pair in pairs for value in pair.split("/")):
            totals[i] += value
    fields = " ".join(
        f"{role}={totals[2 * i]}/{totals[2 * i + 1]}B" for i, role in enumerate(roles)
    )
    return [*lines, f"deepseek expert owner map={HARNESS['MAPS'][arm]} {fields}"]


class RunAbTest(unittest.TestCase):
    def test_checks_inventory_not_just_label_and_totals(self):
        check = HARNESS["checked_placement"]
        for arm in ("A", "B"):
            rows = startup(arm)
            self.assertEqual(len(check(rows, arm)["layers"]), 40)
            with self.assertRaisesRegex(RuntimeError, "inventory differs"):
                check(rows[1:], arm)
            with self.assertRaisesRegex(RuntimeError, "duplicate"):
                check([rows[0], *rows], arm)
            # Reassign the layer rows, leaving the role totals and map ID untouched.
            rows[0], rows[1] = (
                rows[1].replace("layer=1 ", "layer=0 "),
                rows[0].replace("layer=0 ", "layer=1 "),
            )
            with self.assertRaisesRegex(RuntimeError, "layer 0: inventory differs"):
                check(rows, arm)

    def test_summary_excludes_prefill_sample_and_nulls_no_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)

            def jsonl(name, rows):
                (work / name).write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
                )

            requests = [
                {
                    "seed": tokens,
                    "prompt_tokens": 10,
                    "completion_tokens": tokens + 1,
                    "finish_reason": "length",
                    "prompt_tokens_details": {"ninfer": {"decode": {"tokens": tokens}}},
                }
                for tokens in (0, 4)
            ]
            (work / "server.log").write_text("\n".join(startup("A")), encoding="utf-8")
            jsonl(
                "cells.jsonl",
                [
                    {
                        "label": "warm-test",
                        "c": 2,
                        "k": None,
                        "append": None,
                        "elapsed_seconds": 1,
                        "requests": requests,
                    }
                ],
            )
            jsonl(
                "speculation.jsonl",
                [
                    {"type": "session"},
                    *(
                        {
                            "type": "request",
                            "id": i,
                            "outcome": 0,
                            "prompt_tokens": 10,
                            "output_tokens": r["completion_tokens"],
                        }
                        for i, r in enumerate(requests)
                    ),
                    {"type": "drops", "count": 0},
                ],
            )
            jsonl(
                "requests.jsonl",
                [
                    {
                        "event": "request_done",
                        "request": {"sampling": {"seed": r["seed"]}},
                        "result": {"prefix_cache_hit_tokens": 0, "computed_prefill_tokens": 10},
                        "recovery": {"attempts": 0},
                        "timings_seconds": {"decode": 0.5, "prefill": 0.5, "ttft": 0.5},
                    }
                    for r in requests
                ],
            )
            HARNESS["summarize"](work, "A")
            result = json.loads((work / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                [(r["decode_tokens"], r["decode_tok_s"]) for r in result["cells"][0]["requests"]],
                [(0, None), (4, 8.0)],
            )


if __name__ == "__main__":
    unittest.main()
