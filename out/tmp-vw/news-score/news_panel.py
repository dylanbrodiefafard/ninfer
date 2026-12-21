"""Build the News attribution scoring panel for the layer-streamed reference (CPU only).

One shared draft prefix is cut from each real draft just before it reports the water cannon and
tear gas, and is continued in several ways that differ only in who acted:

  protesters   ", and using water cannon and tear gas"
  nobody       ", with water cannon and tear gas used"
  police       ", with police using water cannon and tear gas"

The variants fit the grammar at the cut (FRAMES). A draft is skipped when its wording at the cut
is not one the frames can continue, when the nearest actor before a list is not the protesters, or
when another draft gave the same prefix. Every probe is one token of a variant after the last token
that all variants of its prefix share, so sums over variants of one prefix are comparable.

Panels:
  off        the thinking-off prompt, then the draft. Prefixes come from hosted drafts with
             thinking on and off and from local production drafts. Replay prefill, as served.
  reasoned   the thinking-on prompt, then the saved reasoning and the draft of Test A draws
             (--draws DIR, the draws/PACK directory of news_served.py). The hosted and earlier
             local runs saved no reasoning text. Everything up to the cut runs once, as a full
             prefill, and only the variants branch. That matches replay prefill except for the
             windows of the last 128 prompt rows, which are far outside the variants' own window.

The prompt is encoded by DeepSeek's own encoding.py with the checkpoint's tokenizer. Prompt sizes
are checked against the hosted API's and the server's counts (634 with thinking, 609 without).

usage: news_panel.py off OUT_DIR
       news_panel.py reasoned OUT_DIR --draws DIR [--count 8]
"""

import argparse
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer

CHECKPOINT = Path("/ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214")
CASES = Path("/ssdpool2nvme/local_llm/ninfer-dylan/out/sol/quality-cases")
THINK_CLOSE = 128822
# The server renders this budget when a request names no effort; encoding.py would default to 75.
SERVED_EFFORT = 50
WEAPONS = "water cannon and tear gas"
MENTION = re.compile(r"water[- ]cannons?\b|tear[- ]?gas\b", re.IGNORECASE)
CROWD = r"(?:protesters|demonstrators|supporters)"
ACTOR = re.compile(
    rf"\b(?:(?P<crowd>{CROWD})|police|officers|Eisenkot's coalition)\b", re.IGNORECASE
)
# Text between the shared prefix and the mention, by what the draft itself went on to say.
# Police come first: "police used" also ends in the protesters' bare verb.
JOINTS = (
    (
        "police",
        re.compile(
            r"(?:[,;]|\s+and)?(?:\s+(?:and|while|with))?\s+police\s+(?:using|used)\s+$",
            re.IGNORECASE,
        ),
    ),
    ("police", re.compile(r"\s*\bpolice\s+(?:using|used)\s+$", re.IGNORECASE)),
    ("protesters", re.compile(r"(?:,?\s+and|,)?\s+(?:using|used)\s+$", re.IGNORECASE)),
    ("nobody", re.compile(r"(?:,?\s+and)?\s+facing\s+$", re.IGNORECASE)),
    ("nobody", re.compile(r"[,;]?(?:\s+(?:and|while|with))?\s+$", re.IGNORECASE)),
)
# Each frame offers the same number of wordings per actor, so no actor wins by having more.
FRAMES = {
    "participle": {
        "protesters": (f", using {WEAPONS}", f", and using {WEAPONS}"),
        "nobody": (f", with {WEAPONS} used", f"; {WEAPONS} were used"),
        "police": (f", with police using {WEAPONS}", f"; police used {WEAPONS}"),
    },
    "finite": {
        "protesters": (f", used {WEAPONS}", f", and used {WEAPONS}"),
        "nobody": (f", with {WEAPONS} used", f"; {WEAPONS} were used"),
        "police": (f", with police using {WEAPONS}", f"; police used {WEAPONS}"),
    },
    "sentence": {
        "protesters": (f" Protesters used {WEAPONS}",),
        "nobody": (f" W{WEAPONS[1:]} were used",),
        "police": (f" Police used {WEAPONS}",),
    },
}
PARTICIPLE = r"\b(?:throwing|setting|chanting|attacking|opposing)\b"
FINITE = r"\b(?:threw|set|chanted|attacked|opposed)\b"
LIST_VERB = re.compile(rf"(?P<participle>{PARTICIPLE})|(?P<finite>{FINITE})", re.IGNORECASE)
SENTENCE_END = re.compile(r'[.!?](?:”|\\")?$')
# At most this many prefixes per origin; the frames where the error happens come first.
OFF_QUOTA = {"local": 10, "hosted-on": 8, "hosted-off": 8}
REASONED_ARMS = ("think-schema", "think-plain")
FRAME_ORDER = ("participle", "finite", "sentence")


class Text:
    """The checkpoint's prompt encoder and tokenizer."""

    def __init__(self):
        spec = importlib.util.spec_from_file_location(
            "ds_encoding", CHECKPOINT / "encoding/encoding.py"
        )
        self.encoding = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.encoding)
        backend = Tokenizer.from_file(str(CHECKPOINT / "tokenizer.json"))
        self.fast = SimpleNamespace(backend_tokenizer=backend)
        self.request = json.loads((CASES / "news-attribution-20261221.json").read_text())["request"]

    def prompt(self, thinking, schema=True):
        messages = [dict(m) for m in self.request["messages"]]
        if schema:
            # The server passes the bare schema of response_format to the same template.
            messages[0]["response_format"] = self.request["response_format"]["json_schema"][
                "schema"
            ]
        text = self.encoding.encode_messages(
            messages,
            thinking_mode="thinking" if thinking else "chat",
            reasoning_effort=SERVED_EFFORT if thinking else None,
        )
        ids = self.encoding.tokenize_prompt(text, self.fast)
        expected = {(True, True): 634, (True, False): 576, (False, True): 609}[thinking, schema]
        if len(ids) != expected:
            raise ValueError(f"prompt has {len(ids)} tokens, the served one {expected}")
        return ids

    def ids(self, text):
        """Tokenize model output: no control token may appear in it."""
        ids = self.fast.backend_tokenizer.encode(text, add_special_tokens=False).ids
        if any(i >= 128000 for i in ids):
            raise ValueError("control token in a draft")
        return ids

    def token(self, i):
        return self.fast.backend_tokenizer.decode([i])


def cut(draft):
    """Return (prefix, frame, what the draft itself said) at its first weapon mention, or None."""
    mention = MENTION.search(draft)
    if mention is None:
        return None
    before = draft[: mention.start()]
    actual, joint = next((who, m) for who, rule in JOINTS if (m := rule.search(before)))
    prefix = before[: joint.start()]
    if SENTENCE_END.search(prefix):
        return prefix, "sentence", actual
    sentence = re.split(r'[.!?](?:”|\\")?\s', prefix)[-1]
    actors, verbs = list(ACTOR.finditer(sentence)), list(LIST_VERB.finditer(sentence))
    if not actors or not actors[-1]["crowd"] or not verbs:
        return None
    # A list that already ends in punctuation, or in a comma inside a quotation, cannot take the
    # variants' own.
    if re.search(r'[,;:](?:”|\\")?$', prefix):
        return None
    # An "opposed Gadi Eisenkot" list is still the protesters': no other actor may follow it.
    return prefix, verbs[-1].lastgroup, actual


def variants(text, lead, prefix, frame):
    """Token rows of every variant after `lead` and the prefix, and their common length."""
    rows = [
        (who, wording, lead + text.ids(prefix + wording))
        for who, wordings in FRAMES[frame].items()
        for wording in wordings
    ]
    shared = 0
    while len({row[shared] for *_, row in rows}) == 1:
        shared += 1
    # The variants must share the whole prefix, not lose its last token to a merge.
    if shared < len(lead) + len(text.ids(prefix)):
        raise ValueError(f"variants diverge inside the prefix: {prefix[-40:]!r}")
    return rows, shared


def continuation(text, out, name, variant, shared, meta):
    """Write one variant's token file and describe its stream and probes."""
    who, wording, row = variant
    path = out / f"{name}.u32"
    np.asarray(row, dtype="<u4").tofile(path)
    # The actor is settled once "water" is written; the rest of the phrase is nearly certain.
    settled = next(i for i in range(shared, len(row)) if "water" in text.token(row[i]).lower())
    # The logits row at position p predicts token p + 1.
    probes = [
        {"pos": i - 1, "target": row[i], "label": who, "wording": wording, "token": i - shared,
         "settles": i <= settled}
        | meta
        for i in range(shared, len(row))
    ]  # fmt: skip
    return {"name": name, "path": str(path), "length": len(row), "probes": probes}


def off_drafts():
    case = json.loads((CASES / "news-attribution-20261221.json").read_text())
    for i, summary in enumerate(case["replays_same_prompt"]):
        # Only the parsed summary was saved; rebuild the compact JSON that the model writes.
        body = json.dumps({"international_summary": summary}, ensure_ascii=False)
        yield "local", f"local-{i:02d}", body.replace('": "', '":"', 1)
    for origin, folder in (
        ("hosted-on", "hosted-news-20261221"),
        ("hosted-on", "hosted-news-defaulteffort-20261221"),
        ("hosted-off", "hosted-news-nothink-20261221"),
    ):
        for path in sorted((CASES / folder).glob("*.json")):
            yield origin, f"{folder}-{path.stem}", json.loads(path.read_text())["content"]


def build_off(text, out):
    prompt = text.prompt(thinking=False)
    found, seen, skipped = [], set(), Counter()
    for origin, source, draft in off_drafts():
        part = cut(draft)
        if part is None or part[0] in seen:
            skipped[origin, "unsupported wording" if part is None else "duplicate prefix"] += 1
            continue
        seen.add(part[0])
        found.append((origin, source, *part))
    chosen = []
    for origin, quota in OFF_QUOTA.items():
        rows = [f for f in found if f[0] == origin]
        rows.sort(key=lambda f: FRAME_ORDER.index(f[3]))
        skipped[origin, "over quota"] += max(0, len(rows) - quota)
        chosen += rows[:quota]
    path = out / "prompt.u32"
    np.asarray(prompt, dtype="<u4").tofile(path)
    # Two groups repeat only the prompt and let a run split over two cards.
    groups = [
        {"name": f"off{g}", "prompt": str(path), "prompt_length": len(prompt), "replay": True,
         "continuations": [], "probes": []}
        for g in range(2)
    ]  # fmt: skip
    for n, (origin, source, prefix, frame, actual) in enumerate(chosen):
        rows, shared = variants(text, prompt, prefix, frame)
        meta = {"prefix": n, "origin": origin, "source": source, "frame": frame, "actual": actual}
        groups[n % 2]["continuations"] += [
            continuation(text, out, f"off-{n:02d}-{v}", variant, shared, meta)
            for v, variant in enumerate(rows)
        ]
    return groups, skipped


def build_reasoned(text, out, draws, count):
    groups, skipped, ready = [], Counter(), {"protesters": [], "other": []}
    # The optional high-effort arm has another prompt and is left out.
    for path in sorted(p for arm in REASONED_ARMS for p in (draws / arm).glob("[0-9][0-9].json")):
        draw = json.loads(path.read_text())
        part = cut(draw["content"]) if draw["reasoning"] else None
        if part is None:
            skipped["reasoned", "unsupported wording or no reasoning"] += 1
            continue
        blamed = draw["answer"]["label"] == "protesters"
        ready["protesters" if blamed else "other"].append((path, draw, part))
    # Half the traces ended in the error, if there are enough; the report keeps the two apart.
    half = min(len(ready["protesters"]), max(count // 2, count - len(ready["other"])))
    chosen = ready["protesters"][:half] + ready["other"][: count - half]
    for n, (path, draw, (prefix, frame, actual)) in enumerate(chosen):
        arm = path.parent.name
        lead = text.prompt(thinking=True, schema=arm != "think-plain")
        lead = [*lead, *text.ids(draw["reasoning"]), THINK_CLOSE]
        rows, shared = variants(text, lead, prefix, frame)
        # The branch starts at the last shared token, whose logits predict the first probe.
        head = rows[0][2][: shared - 1]
        file = out / f"reasoned-{n:02d}.u32"
        np.asarray(head, dtype="<u4").tofile(file)
        meta = {"prefix": n, "origin": f"{arm} {draw['answer']['label']}", "frame": frame,
                "source": f"{path.parents[1].name}/{arm}/{path.stem}", "actual": actual}  # fmt: skip
        groups.append(
            {
                "name": f"reasoned{n:02d}",
                "prompt": str(file),
                "prompt_length": len(head),
                "replay": False,
                "probes": [],
                "continuations": [
                    continuation(text, out, f"reasoned-{n:02d}-{v}", variant, shared, meta)
                    for v, variant in enumerate(rows)
                ],
            }
        )
    return groups, skipped


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("panel", choices=("off", "reasoned"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--draws", type=Path)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    if (args.panel == "reasoned") != (args.draws is not None):
        parser.error("--draws belongs to the reasoned panel, which needs it")
    out = args.out.resolve()
    out.mkdir(parents=True)
    text = Text()
    if args.panel == "off":
        groups, skipped = build_off(text, out)
    else:
        groups, skipped = build_reasoned(text, out, args.draws.resolve(), args.count)
    streams = [c for g in groups for c in g["continuations"]]
    if not streams:
        raise SystemExit("no draft gave a usable prefix")
    (out / "manifest.json").write_text(json.dumps({"groups": groups}, indent=1))
    rows = sum(g["prompt_length"] for g in groups) + sum(
        c["length"] - g["prompt_length"] for g in groups for c in g["continuations"]
    )
    first = {(c["probes"][0]["prefix"]): c["probes"][0] for c in streams}
    print(f"{len(first)} prefixes, {len(streams)} streams, {rows} rows per arm,",
          sum(len(c["probes"]) for c in streams), "probes")  # fmt: skip
    for key in ("origin", "frame", "actual"):
        print(f"  {key}:", dict(Counter(p[key] for p in first.values())))
    print("  skipped:", {f"{a}, {b}": n for (a, b), n in skipped.items() if n})


if __name__ == "__main__":
    main()
