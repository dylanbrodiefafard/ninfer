"""Build the thinking-off prose panel for the layer-streamed reference (CPU only).

Our packed 1214 build writes far more visible text than the hosted full model with thinking off.
This panel scores the decisions behind that on identical contexts, so that arms differ only in
weights. Decisions, one probe each (the logits row at position p predicts token p + 1):

  start   the first token of an assistant turn: "\\n\\n" opens a tool call at once; anything else is
          prose, the end of the turn, or a stray </think>
  opener  after that "\\n\\n": does "<" (the call block) follow? Checks the reading of `start`
  end     the last token of a paragraph of prose: end the turn, or break the paragraph
  open    after the paragraph break: open a tool call, or write another paragraph

Groups, by name prefix (select a run with --groups):
  served-a-, served-b-   the first request of each of the 15 comparable local tries, exactly as our
          server rendered it. The packed build's real choice is recorded, so `packed` checks the
          scoring and `full` shows what the uncompressed model does with the same prompt
  hosted-a-, hosted-b-   the first request of the hosted try of the same functions. Its brief
          reports that ctx.h failed to build, which no local brief does, and other lines differ too
  turn-   six hosted tries. The first request is a replay prefill, as served. The rest of the try is
          teacher-forced behind it as one decode continuation: all 40 layers run over its tool
          results, where serving would prefill them by replay. Later turns are therefore secondary
  late-   one later turn of each `turn-` try as its own replay prefill: checks that approximation
  ours-   a hosted first request with only our system prompt and tool rendering ("strict": false and
          our model name): separates those from the brief
  aloud-  a local turn that reasoned aloud until </think>, on its own exact prompt. The packed build
          wrote this text, so its level is biased; use it only for paragraph ends

The a and b halves alternate in name order. Batches are complete on their own and off_report.py
joins them.

Every request is rebuilt with pi's converters and DeepSeek's encoding.py and must have the token
count that the API or our server reported; every later request must extend the one before it.
The output holds private text as token files: keep it in the private area.

usage: off_panel.py OUT_DIR
then:  NEWS_MIN_GIB=65 NEWS_CAP_MIN=150 gpu.sh --pair OUT_DIR/a.log --manifest OUT_DIR/manifest.json \\
           --groups served-a- --arms full,prsrc,priq,packed --out OUT_DIR/a.json
       the same for served-b-, hosted-a- and hosted-b-. The `turn-` run holds more rows in host
       memory: leave NEWS_MIN_GIB at its default of 75, set NEWS_CAP_MIN=270 and add the null arm.
       Without --pair a run uses the RTX 5090.
"""

import argparse
import csv
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from news_panel import THINK_CLOSE, Text

FL = Path("/ssdpool2nvme/game_ports/fantasy_life_3ds_decomp")
TRIES = FL / "logs/trials/deepseek-local-ab/ninfer-off-tries.tsv"
EOS, BREAK, CALL = 1, 271, 30  # "\n\n" and "<"
DSML = 128825
# Every hosted try whose whole continuation fits one runner window of about 8,000 rows and that was
# never compacted. Nothing here looks at how much prose either side wrote.
TURN_TRIES = (
    "fn_00325204", "fn_001B8628", "fn_004006E0", "fn_002A5AC8", "fn_0020AFC8", "fn_0044710C",
)  # fmt: skip
REPLAY_WINDOW = 128  # A shorter append is served by the full forward, not by replay.
OURS = ("fn_001B8628", "fn_0044710C")
ALOUD = ("fn_0044710C", 8)
MAX_CONTINUATION = 9000
# Row-layers per second summed over arms, from the 59,027-row gctxa group of 2026-12-19: 7 arms in
# 3,306 s on the RTX 5090, 4 arms in 3,590 s on an R9700.
RATE = {"5090": 3040, "R9700": 1600}


def transcripts():
    with TRIES.open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            path = Path(row["transcript"])
            yield (row["side"], row["func"]), path if path.is_absolute() else FL / path


def requests(path):
    """Return (messages before each assistant message, that message), up to the first compaction."""
    history, turns = [], []
    with path.open() as file:
        for line in file:
            if line.startswith('{"type":"entry_appended"'):
                break
            if not line.startswith('{"type":"message_end"'):
                continue
            message = json.loads(line)["message"]
            if message["role"] == "assistant":
                turns.append((list(history), message))
            history.append(message)
    return turns


def bodies(histories):
    script = Path(__file__).with_name("off_bodies.mjs")
    done = subprocess.run(
        ["node", script], input=json.dumps(histories), text=True, stdout=subprocess.PIPE, check=True
    )
    return json.loads(done.stdout)


def encode(text, body, strict=False):
    messages = [dict(m) for m in body["messages"]]
    tools = [dict(t, function=dict(t["function"])) for t in body["tools"]]
    for tool in tools:
        if strict:
            # Our server appends an omitted `strict` as the last key of the function.
            tool["function"]["strict"] = False
        else:
            tool["function"].pop("strict", None)
    messages[0]["tools"] = tools
    prompt = text.encoding.encode_messages(messages, thinking_mode="chat")
    return text.encoding.tokenize_prompt(prompt, text.fast)


def prompt_tokens(message):
    usage = message["usage"]
    return usage["input"] + usage["cacheRead"] + usage["cacheWrite"]


def model_of(message):
    return {k: message[k] for k in ("model", "provider", "api")}


def rebuild(text, side, turns):
    """Token rows of every request of a try, and of its last request plus the final message."""
    selected = model_of(turns[0][1])
    histories = {str(i): {"messages": h, "selected": selected} for i, (h, _) in enumerate(turns)}
    histories["all"] = {"messages": [*turns[-1][0], turns[-1][1]], "selected": selected}
    built = bodies(histories)
    strict = side == "local"
    rows = [encode(text, built[str(i)], strict) for i in range(len(turns))]
    whole = encode(text, built["all"], strict)
    for row, (_, message) in zip(rows, turns, strict=True):
        if len(row) != prompt_tokens(message):
            raise ValueError(f"rebuilt {len(row)} tokens, reported {prompt_tokens(message)}")
        if whole[: len(row)] != row:
            raise ValueError("a later request does not extend an earlier one")
    return rows, whole, built


def turn_probes(text, row, first, stop, meta):
    """Probes of the assistant turn row[first:stop]; its last token is EOS or </think>."""
    body = row[first:stop]
    if body[-1] not in (EOS, THINK_CLOSE):
        raise ValueError("the turn has no end")
    prose = body.index(DSML) - 1 if DSML in body else len(body) - 1
    calls = DSML in body
    at_once = body[0] == BREAK and calls and prose == 1
    wrote = "call" if at_once else "prose"
    probes = [{"pos": first - 1, "target": BREAK, "kind": "start", "wrote": wrote} | meta]
    if at_once:
        probes.append({"pos": first, "target": CALL, "kind": "opener", "wrote": wrote} | meta)
        return probes
    part = 0
    for i in range(1, prose):
        if "\n\n" not in text.token(body[i]):
            continue
        wrote = "call" if calls and i == prose - 1 else "prose"
        for kind, pos, target in (("end", i - 1, body[i]), ("open", i, CALL)):
            probes.append(
                {"pos": first + pos, "target": target, "kind": kind, "wrote": wrote, "part": part}
                | meta
            )
        part += 1
    if not calls:
        probes.append(
            {"pos": first + prose - 1, "target": body[-1], "kind": "end", "wrote": "stop",
             "part": part} | meta
        )  # fmt: skip
    # Two breaks in a row share a position: the first probe there stands for both.
    return list({p["pos"]: p for p in reversed(probes)}.values())[::-1]


def group(out, name, row, prompt_length, probes):
    """One replay prefill, and the rest of `row`, if any, as its only continuation."""
    path = out / f"{name}.u32"
    np.asarray(row, dtype="<u4").tofile(path)
    result = {
        "name": name, "prompt": str(path), "prompt_length": prompt_length, "replay": True,
        "probes": [p for p in probes if p["pos"] < prompt_length], "continuations": [],
    }  # fmt: skip
    if len(row) > prompt_length:
        rest = [p for p in probes if p["pos"] >= prompt_length]
        result["continuations"].append(
            {"name": f"{name}-rest", "path": str(path), "length": len(row), "probes": rest}
        )
    return result


def late_turn(rows, whole):
    """The first turn in the second half of a try, but not its last, that serving would replay."""
    for turn in range(len(rows) // 2, len(rows) - 1):
        appended = len(rows[turn]) - whole.index(EOS, len(rows[turn - 1])) - 1
        if appended >= REPLAY_WINDOW:
            return turn
    raise ValueError("no later turn has a replayed prefill")


def first_requests(text, out, paths):
    """The first request of both sides for every function whose two tries were not resumed."""
    first = {}
    for (side, func), path in paths.items():
        history, message = requests(path)[0]
        users = [m for m in history if m["role"] == "user"]
        # A resumed try starts with a short note, and its earlier history is not in the transcript.
        if len(users) == 1 and len(json.dumps(users[0]["content"])) > 1000:
            first[func, side] = history, message
    funcs = sorted(f for f, side in first if side == "local" and (f, "hosted") in first)
    groups = []
    for side, name in (("local", "served"), ("hosted", "hosted")):
        built = bodies(
            {f: {"messages": first[f, side][0], "selected": model_of(first[f, side][1])}
             for f in funcs}
        )  # fmt: skip
        for i, func in enumerate(funcs):
            message = first[func, side][1]
            row = encode(text, built[func], strict=side == "local")
            if len(row) != prompt_tokens(message):
                raise ValueError(f"rebuilt {len(row)} tokens, reported {prompt_tokens(message)}")
            prose = any(p["type"] == "text" and p["text"] for p in message["content"])
            probe = {"pos": len(row) - 1, "target": BREAK, "kind": "start",
                     "wrote": "prose" if prose else "call", "try": func, "turn": 0, "last": False,
                     "origin": side}  # fmt: skip
            groups.append(group(out, f"{name}-{'ab'[i % 2]}-{func}", row, len(row), [probe]))
    return groups


def build(text, out):
    paths = dict(transcripts())
    groups, notes = first_requests(text, out, paths), Counter()
    tries = {}
    for func in TURN_TRIES:
        turns = requests(paths["hosted", func])
        rows, whole, built = tries[func] = rebuild(text, "hosted", turns)
        probes = []
        for turn, (row, (_, message)) in enumerate(zip(rows, turns, strict=True)):
            first = len(row)
            stop = whole.index(EOS, first) + 1
            notes[f"output count off by {stop - first - message['usage']['output']}"] += 1
            meta = {"try": func, "turn": turn, "last": turn == len(turns) - 1, "origin": "hosted"}
            probes += turn_probes(text, whole, first, stop, meta)
        # The closing EOS predicts nothing that is scored.
        row = whole[: stop - 1]
        if len(row) - len(rows[0]) > MAX_CONTINUATION:
            raise ValueError(f"{func}: continuation of {len(row) - len(rows[0])} rows")
        groups.append(group(out, f"turn-{func}", row, len(rows[0]), probes))

    for func, (rows, whole, _) in tries.items():
        turn = late_turn(rows, whole)
        meta = {"try": func, "turn": turn, "last": False, "origin": "hosted"}
        stop = whole.index(EOS, len(rows[turn])) + 1
        start = turn_probes(text, whole, len(rows[turn]), stop, meta)[:1]
        groups.append(group(out, f"late-{func}", rows[turn], len(rows[turn]), start))

    for func in OURS:
        history, message = requests(paths["local", func])[0]
        local = bodies({"0": {"messages": history, "selected": model_of(message)}})["0"]
        system, built = local["messages"][0], tries[func][2]["0"]
        body = {"messages": [system, *built["messages"][1:]], "tools": built["tools"]}
        row = encode(text, body, strict=True)
        probe = {"pos": len(row) - 1, "target": BREAK, "kind": "start", "wrote": "none",
                 "try": func, "turn": 0, "last": False, "origin": "hosted"}  # fmt: skip
        groups.append(group(out, f"ours-{func}", row, len(row), [probe]))

    func, turn = ALOUD
    turns = requests(paths["local", func])[: turn + 1]
    rows, whole, _ = rebuild(text, "local", turns)
    # The server hid the </think> that ended this turn; the rebuilt message ends in EOS instead.
    row = [*whole[:-1], THINK_CLOSE]
    notes["aloud output count difference"] = (
        len(row) - len(rows[-1]) - turns[-1][1]["usage"]["output"]
    )
    meta = {"try": func, "turn": turn, "last": False, "origin": "local"}
    probes = turn_probes(text, row, len(rows[-1]), len(row), meta)
    groups.append(group(out, f"aloud-{func}", row[:-1], len(rows[-1]), probes))
    return groups, notes


def row_layers(g):
    """Rows times layers of one arm: replay runs the decoder half only on the last 128 rows."""
    rest = sum(c["length"] - g["prompt_length"] for c in g["continuations"])
    return 20 * (g["prompt_length"] + 128) + 40 * rest


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out.resolve()
    os.umask(0o077)
    out.mkdir(parents=True)
    groups, notes = build(Text(), out)
    (out / "manifest.json").write_text(json.dumps({"groups": groups}, indent=1))
    for g in groups:
        kinds = Counter(p["kind"] for s in (g, *g["continuations"]) for p in s["probes"])
        length = max([g["prompt_length"], *(c["length"] for c in g["continuations"])])
        print(f"{g['name']}: prompt {g['prompt_length']}, rows {length}, {dict(kinds)}")
    print(dict(notes))
    for stage, arms in (
        ("served-a-", 4), ("served-b-", 4), ("hosted-a-", 4), ("hosted-b-", 4), ("turn-", 5),
        ("late-", 5), ("ours-", 5), ("aloud-", 5),
    ):  # fmt: skip
        chosen = [g for g in groups if g["name"].startswith(stage)]
        work = arms * sum(row_layers(g) for g in chosen)
        print(f"{stage} {len(chosen)} groups, {arms} arms, {work / 1e6:.1f}M row-layers:",
              f"{work / RATE['5090'] / 60:.0f} min on the 5090,",
              f"{work / RATE['R9700'] / 120:.0f} min on the R9700 pair if split evenly")  # fmt: skip


if __name__ == "__main__":
    main()
