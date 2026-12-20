"""Judging stage helper for the private completeness judge (a Claude subagent, never pi).

The judge reads private reply text in place and writes only reason codes; nothing it reads is
quoted, logged or sent anywhere. Work lists are written by analyze.py.

usage:
  judge.py status ROOT ARM          counts only: work-list rows by set, judged coverage
  judge.py render ROOT ARM INDEX    print work-list row INDEX for the judge to read: its sets,
                                    finish, capture_sha256, then the reasoning tail and the full
                                    visible answer (PRIVATE TEXT: for the judge's own context
                                    only); refuses a capture that changed since analysis

judged.json (ROOT/analysis/<ARM>-judged.json), written by the judge:
  {"worklist_sha256": <from the work list>,
   "rows": [{"key": K, "sample": N, "code": CODE, "capture_sha256": <the row's, as rendered>,
             ["answer_before_leak": bool, "revision_promised_missing": bool]}, ...]}
  exactly one row per work-list row; CODE from common.JUDGE_CODES, defined in
  eot-ab-20261219-1632/completeness.json ("reason_codes").
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

REASONING_TAIL_CHARS = 4000


def load(root, arm):
    root = c.private_dir(Path(root))
    analysis = c.private_dir(root / "analysis")
    work = json.loads(c.read_private(analysis, f"{c.safe_key(arm)}-worklist.json"))
    return root, analysis, work


def status(root, arm):
    _, analysis, work = load(root, arm)
    codes, reason = c.read_judgement(analysis, f"{arm}-judged.json", work["rows"])
    print(
        json.dumps(
            dict(
                rows=len(work["rows"]),
                sets=dict(Counter("+".join(i["sets"]) for i in work["rows"])),
                judged=reason or "complete",
                codes=None if codes is None else dict(Counter(codes.values())),
            )
        )
    )


def render(root, arm, index):
    root, _, work = load(root, arm)
    item = work["rows"][int(index)]
    key, name = item["file"].split("/")
    directory = c.private_dir(root / "arms" / c.safe_key(arm) / c.safe_key(key))
    text = {"reasoning_content": [], "content": []}
    finish = None
    calls = 0
    # Render only the bytes the analyzer scored: the code the judge writes binds this digest.
    raw = c.read_private(directory, name)
    if hashlib.sha256(raw).hexdigest() != item["capture_sha256"]:
        raise c.RowError("capture_changed_since_analysis")
    for event in c.sse_events(raw.splitlines()):  # The scorer's framing: no line is skipped.
        if event is c.DONE:
            continue
        for choice in event.get("choices") or ():
            delta = choice.get("delta") or {}
            for channel in text:
                if isinstance(delta.get(channel), str):
                    text[channel].append(delta[channel])
            calls += len(delta.get("tool_calls") or ())
            finish = choice.get("finish_reason") or finish
    reasoning = "".join(text["reasoning_content"])
    print(
        f"== row {index}: key={key} sample={item['sample']} sets={item['sets']} "
        f"finish={finish} tool_call_deltas={calls} reasoning_chars={len(reasoning)} "
        f"capture_sha256={item['capture_sha256']}"
    )
    print("== reasoning tail ==")
    print(reasoning[-REASONING_TAIL_CHARS:])
    print("== visible answer ==")
    print("".join(text["content"]))


if __name__ == "__main__":
    try:
        {"status": status, "render": render}[sys.argv[1]](*sys.argv[2:])
    except c.RowError as error:
        raise SystemExit(f"refused: {error.reason}") from None
