"""Build the candidate-4 fit and held-out panels for the layer-streamed reference (CPU only).

Fit groups collect the full model's routes; held-out groups score arms. A group is one prompt, with
optional continuations. Replay groups follow the served prefill: layers 0-19 run every prompt row,
layers 20-39 only its last 128 rows and every continuation row. Other groups run every row at every
layer, because their prompt contains earlier native replies that serving decoded.

`labels` (one byte per row) marks a row that predicts a token of a native reply. Continuation rows
and the last prompt row of a replay group are always such rows.

Workloads
  news     News app requests with the hosted full model's replies, by that set's own story split;
           built on its own with --news, because the replies arrive later than the rest
  newscase the known-wrong request with replies from the hosted full model (held-out only)
  off      hosted thinking-off calls, by the set's own train and holdout tasks
  offdec   hosted thinking-off decompilation tries, three for fit and two held out
  start    the first token of a turn, thinking off, on our exact first decompilation prompts
           (held-out only): the target is "\\n\\n", which opens a tool call; anything else is prose
  code, dec  the audited v4 holdout sessions (held-out only: v4 routes already cover the fit)
  turn     turn-control decision rows of the ATTR/c3 calibration contexts (held-out guardrail)

Everything written here holds private text and stays under the private directory.
usage: inputs.py OUT_DIR          every workload but News
       inputs.py OUT_DIR --news   News only, from the calls saved so far
       inputs.py OUT_DIR --offdec thinking-off decompiling only: hosted conversations about functions
                                  that no other fit text names, in OUT_DIR/{part-1,part-2,fit}
       inputs.py OUT_DIR --starts turn starts as a kind of their own: the corpus of `--offdec`, and the
                                  thinking-off sequences of the main corpus with only their starts counted
"""

import argparse
import csv
import hashlib
import json
import os
import re
import runpy
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
from tools.reference.deepseek_v4_1_flash.measure_native_routing import (
    FULL_GROUPS,
    REPLAY_ONLY,
    calibration_input,
)

PRIVATE = Path("/home/battlefront/ai/deepseek-1214-calib/private")
VENDOR = PRIVATE.parent / "tools/vendor/1214"
NEWS = PRIVATE / "news-sample-20261221"
NEWS_SET = PRIVATE / "hosted-news-set-20261221"
OFF = PRIVATE / "hosted-off-set-20261221"
OFF_PANEL = PRIVATE / "fl-thinking-off-20261221/panel-served/manifest.json"
V4 = PRIVATE / "corrected-calib-1214-v4/evaluation"
V4_FIT = PRIVATE / "corrected-calib-1214-v4/calibration/manifest.json"
TURN_PANEL = PRIVATE / "c3-tests-20261219-173141/panel/manifest.json"
CASES = Path("/ssdpool2nvme/local_llm/ninfer-dylan/out/sol/quality-cases")
SERVED_EFFORT = 50  # The server's default when a request names no effort.
NATIVE_MODEL = 5  # The v4 evidence sidecar's code for native DeepSeek text.
WORK = PRIVATE / "pi-sessions-20261221"
BODIES = Path(__file__).resolve().parents[1] / "news-score/off_bodies.mjs"
NEWS_FIT_ROWS, NEWS_TEST_ROWS, NEWS_CASE_ROWS = 540_000, 48_000, 12_000
NEWS_LEAST = 3  # Calls of every News kind before the daily weights decide.
WORK_ROWS, CHAT_SESSION_ROWS = 160_000, 16_000
BIAS_SET = Path("/ssdpool2nvme/local_llm/news_article_summarizer_9000/evals/bias/set_v1.jsonl")
EOS = 1
ASSISTANT, THINK, THINK_END, DSML = 128804, 128821, 128822, 128825
TAIL = 128  # Prompt rows that the served decoder layers still run before a reply.
CONTEXT_COHORTS = {"chat_context", "valcraft_context"}  # v4 sessions without a native reply.
PROBES = 128  # Scored rows per group.
CODE = (6, 12, 20, 26, 27)
DEC = (42, 50)
OFFDEC_FIT = ("fn_00325204", "fn_001B8628", "fn_004006E0")
OFFDEC_TEST = ("fn_002A5AC8", "fn_0020AFC8")
# The functions whose first turns the start tests use, so none of them may enter a fit.
OFFDEC_MORE_TEST = (
    "_ZN25cAppUIStatusFramePageMarkD0Ev",
    "_ZN31cAppUILicenseInspectorFrameInfoD0Ev",
    "fn_001E0EB0",
    "fn_002E4FD0",
    "fn_00453E3C",
    "fn_00120B48",
    "fn_001CD2A8",
    "fn_002F0C7C",
)
OFFDEC_TAIL, OFFDEC_FIT_ROWS = 4_500, 28_000
FL = Path("/ssdpool2nvme/game_ports/fantasy_life_3ds_decomp")
TRIES = FL / "logs/trials/deepseek-local-ab/ninfer-off-tries.tsv"
MAIN_CORPUS = PRIVATE / "c4x-20261221/panel/corpus"
OFFDEC_CORPUS = PRIVATE / "c4x-20261221/offdec2/fit/panel/corpus"
START_TEST = "served-b-"  # The `served-a-` prompts localised the failure; these did not.
START = 4
CALL_BREAK = 271  # "\n\n"
OFF_TEST_ROWS = 24_000
TURN = 8  # Calibration contexts of the turn-control guardrail.


class Encoder:
    def __init__(self):
        self.lib = runpy.run_path(str(VENDOR / "encoding.py"))
        self.tokenizer = SimpleNamespace(
            backend_tokenizer=Tokenizer.from_file(str(VENDOR / "tokenizer.json"))
        )

    def ids(self, messages, thinking):
        text = self.lib["encode_messages"](
            messages,
            thinking_mode="thinking" if thinking else "chat",
            reasoning_effort=SERVED_EFFORT if thinking else None,
        )
        return self.lib["tokenize_prompt"](text, self.tokenizer)


def fraction(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 2**32


def probes_at(positions, ids):
    positions = np.asarray(sorted(positions))
    if len(positions) > PROBES:
        positions = positions[np.linspace(0, len(positions) - 1, PROBES).astype(int)]
    return [{"pos": int(p), "target": int(ids[p + 1])} for p in positions]


class Panel:
    def __init__(self, out):
        self.out, self.groups = out, []

    def save(self, name, ids):
        path = self.out / f"{name}.u32"
        np.asarray(ids, "<u4").tofile(path)
        return str(path)

    def replay(self, workload, name, prompt, replies=(), key=None, budget=None):
        """A served request: replay prefill, then each native reply as decode. Reasoning past the
        app's token `budget` runs as context but is not scored: the server never writes it."""
        name = f"{workload}-{name}"
        groups = {
            "name": name,
            "workload": workload,
            "cluster": key or name,
            "prompt": self.save(name, prompt),
            "prompt_length": len(prompt),
            "replay": True,
            "thinking_budget": budget,
            "probes": [],
            "continuations": [],
        }
        for i, reply in enumerate(replies):
            ids = [*prompt, *reply]
            # The last row has no known next token.
            groups["continuations"].append(
                {
                    "name": f"{name}-r{i}",
                    "path": self.save(f"{name}-r{i}", ids),
                    "length": len(ids),
                    "probes": probes_at(
                        sorted(
                            set(range(len(prompt), len(ids) - 1))
                            - set(overlong(ids, len(prompt), budget))
                        ),
                        ids,
                    ),
                }
            )
        self.groups.append(groups)

    def whole(self, workload, name, ids, native, key=None):
        """A conversation whose native replies are interior: every row runs at every layer."""
        name = f"{workload}-{name}"
        labels = np.zeros(len(ids), np.uint8)
        labels[: len(native)] = native
        path = self.out / f"{name}.labels.u8"
        labels.tofile(path)
        self.groups.append(
            {
                "name": name,
                "workload": workload,
                "cluster": key or name,
                "prompt": self.save(name, ids),
                "prompt_length": len(ids),
                "replay": False,
                "labels": str(path),
                "probes": probes_at(np.flatnonzero(labels[:-1]), ids),
                "continuations": [],
            }
        )

    def write(self):
        path = self.out / "manifest.json"
        path.write_text(json.dumps({"groups": self.groups}))
        rows = defaultdict(Counter)
        for g in self.groups:
            tail = sum(c["length"] - g["prompt_length"] for c in g["continuations"])
            rows[g["workload"]].update(
                groups=1,
                encoder_rows=g["prompt_length"] + tail,
                decoder_rows=(128 if g["replay"] else g["prompt_length"]) + tail,
                probes=len(g["probes"]) + sum(len(c["probes"]) for c in g["continuations"]),
            )
        return {k: dict(v) for k, v in rows.items()}


class Corpus:
    """Fit sequences for collect.py: every row runs at every layer and carries one class."""

    IGNORED = 255

    def __init__(self, out):
        self.out, self.sessions, self.classes = out, [], []

    def code(self, name):
        if name not in self.classes:
            self.classes.append(name)
        return self.classes.index(name)

    def add(self, workload, ids, kinds, key="", half=None, session=None):
        """`kinds` names the kind of each row; None leaves the row out of every class. `key` puts
        all sequences of one task or story into the same half."""
        stem = f"{len(self.sessions):04d}"
        if half is None:
            half = "AB"[fraction("half " + key) < 0.5]
        kinds = np.asarray(kinds, dtype=object)
        labels = np.full(len(ids), self.IGNORED, np.uint8)
        for kind in sorted(set(kinds) - {None}):
            labels[kinds == kind] = self.code(f"{workload}/{kind}/{half}")
        np.asarray(ids, "<u4").tofile(self.out / f"{stem}.u32")
        labels.tofile(self.out / f"{stem}.labels.u8")
        self.sessions.append(
            {"tokens": f"{stem}.u32", "labels": f"{stem}.labels.u8", "length": len(ids),
             "workload": session or workload}
        )  # fmt: skip

    def panel(self, panel, order):
        """The fit panel's sequences, one per prompt or reply, in the given workload order."""
        for workload in order:
            for g in panel.groups:
                if g["workload"] != workload:
                    continue
                size = g["prompt_length"]
                for c in g["continuations"] or [{"path": g["prompt"], "length": size}]:
                    ids = np.fromfile(c["path"], "<u4")[: c["length"]]
                    reply = np.zeros(len(ids), bool)
                    if "labels" in g:
                        reply[:] = np.fromfile(g["labels"], np.uint8)[: len(ids)] != 0
                    elif workload == "offdec":
                        reply = reply_rows(ids)
                    else:
                        reply[size - 1 : -1] = True
                    kinds = row_kinds(ids, reply)
                    late = np.zeros(len(ids), bool)
                    late[overlong(ids, size, g.get("thinking_budget"))] = True
                    kinds[late & (kinds == "reasoning")] = "overlong"
                    self.add(workload, ids, kinds, g["cluster"])

    def write(self):
        (self.out / "manifest.json").write_text(
            json.dumps({"classes": self.classes, "sessions": self.sessions})
        )
        rows = Counter()
        for s in self.sessions:
            labels = np.fromfile(self.out / s["labels"], np.uint8)
            for code, count in zip(*np.unique(labels, return_counts=True), strict=True):
                rows["ignored" if code == self.IGNORED else self.classes[code]] += int(count)
        return dict(rows)


def overlong(ids, start, budget):
    """The rows that predict reasoning past the first `budget` tokens of a reply at `start`."""
    if budget is None:
        return []
    ids = np.asarray(ids)
    ends = np.flatnonzero(ids[start:] == THINK_END)
    end = start + int(ends[0]) if len(ends) else len(ids)
    return list(range(min(start + budget, end) - 1, end - 1))


def reply_rows(ids):
    """Rows that predict a token of an assistant turn: from its opening mark to its end token."""
    ids = np.asarray(ids)
    out, inside = np.zeros(len(ids), bool), False
    for i, token in enumerate(ids.tolist()):
        out[i] = inside or token == ASSISTANT
        inside = out[i] and token != EOS
        if token == EOS:
            out[i] = False
    out[-1] = False  # Its target is outside the sequence.
    return out


def row_kinds(ids, reply):
    """The kind of each row: a reply row by the part its target is in, any other row `context`."""
    ids = np.asarray(ids)
    kinds, part = np.full(len(ids), "context", dtype=object), "text"
    for i, token in enumerate(ids.tolist()):
        if token == ASSISTANT:
            part = "reasoning"
        elif token == THINK_END:
            part = "text"
        elif token == DSML and part == "text":
            part = "tool_call"
        if reply[i]:
            kinds[i] = part
    return split_kinds(ids, kinds)


def split_kinds(ids, kinds):
    """Take the decisive rows out of the bulk kinds. Uncounted rows (None) stay uncounted.

    first    the first row of the sequence, whose activations are far larger than any other's
    control  rows that read or predict a turn or thinking mark, and the three rows that open a
             call block: they predict the line break, `<` and the first DSML token
    tail     context rows among the last 128 before an assistant mark
    `ids` may hold one token more than `kinds`: the target of the last row.
    """
    ids, size = np.asarray(ids), len(kinds)
    marks = np.isin(ids, (ASSISTANT, THINK, THINK_END, EOS))
    control = np.zeros(len(ids), bool)
    control |= marks
    control[:-1] |= marks[1:]
    tail, called = np.zeros(len(ids), bool), True
    for i, token in enumerate(ids.tolist()):
        if token == ASSISTANT:
            tail[max(0, i - TAIL) : i] = True
            called = False
        elif token == EOS:
            called = True  # A DSML token outside an assistant turn opens no call.
        elif token == DSML and not called:
            control[max(0, i - 3) : i] = True
            called = True
    out = np.array(kinds, dtype=object)
    counted = np.array([k is not None for k in out])
    out[tail[:size] & (out == "context")] = "tail"
    out[control[:size] & counted] = "control"
    if counted[0]:
        out[0] = "first"
    return out


def loops(text):
    """A reply that repeats one word thirty times in a row, or one line ten times."""
    for items, limit in ((text.split(), 30), (text.splitlines(), 10)):
        run, last = 0, None
        for item in items:
            run = run + 1 if item == last and item.strip() else 1
            last = item
            if run >= limit:
                return True
    return False


def work_histories():
    """Today's coding sessions on 1214 up to their first compaction, without looping ones."""
    files, skipped = {}, Counter()
    for line in (WORK / "new_turns.jsonl").read_text().split("\n"):
        if line and (turn := json.loads(line))["model"] == "private-coder":
            if turn["resumed_from_earlier_day"]:
                skipped["started on an earlier day"] += 1
            else:
                files[turn["session_file"]] = turn
    out = {}
    for name in sorted(files):
        messages = []
        for line in (WORK / name).read_text().split("\n"):
            entry = json.loads(line) if line else {"type": ""}
            if entry["type"] == "compaction":
                break
            if entry["type"] == "message":
                messages.append(entry["message"])
        while messages and messages[-1]["role"] != "assistant":
            messages.pop()
        replies = [m for m in messages if m["role"] == "assistant"]
        text = [p.get("text", "") + p.get("thinking", "") for m in replies for p in m["content"]]
        if any(m.get("model") != "private-coder" for m in replies) or not replies:
            skipped["sessions with another model or no reply"] += 1
        elif any(map(loops, text)):
            skipped["sessions with a loop"] += 1
        else:
            selected = {k: replies[-1][k] for k in ("model", "provider", "api")}
            out[name] = {"messages": messages, "selected": selected}
    return out, dict(skipped)


def add_work(encoder, corpus):
    """The head of each session as one sequence. The replies are the served pack's own text."""
    histories, skipped = work_histories()
    done = subprocess.run(
        ["node", str(BODIES)], input=json.dumps(histories), text=True, stdout=subprocess.PIPE,
        check=True,
    )  # fmt: skip
    rows = 0
    for name, body in sorted(json.loads(done.stdout).items(), key=lambda x: fraction(x[0])):
        messages = body["messages"]
        if messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        ids = encoder.ids(messages, True)[:CHAT_SESSION_ROWS]
        reply = reply_rows(ids)
        if rows + len(ids) > WORK_ROWS or not reply.any():
            continue
        rows += len(ids)
        corpus.add("work", ids, row_kinds(ids, reply), name)
    return skipped


def add_v4_fit(corpus):
    """The audited v4 fit with its own row classes; sessions without a native reply come last."""
    fit = calibration_input(V4_FIT)
    rows = json.loads(V4_FIT.read_text())["sessions"]
    order = sorted(range(len(rows)), key=lambda i: rows[i]["cohort"] in CONTEXT_COHORTS)
    for i in order:
        session = fit.sessions[i]
        ids = np.fromfile(session.path, "<u4")[: session.length + 1]
        kinds = np.full(session.length, None, dtype=object)
        owners = set()
        span = fit.labels[session.offset : session.offset + session.length]
        for label in np.unique(span).tolist():
            half, group = divmod(label, len(FULL_GROUPS))
            if label == REPLAY_ONLY or FULL_GROUPS[group] == "excluded_foreign":
                continue
            domain, role = FULL_GROUPS[group].split("/")
            kinds[span == label] = role
            owners.add((domain, "AB"[half]))
        if len(owners) != 1:
            raise ValueError("a v4 session needs exactly one domain and half")
        domain, half = owners.pop()
        workload = {"work": "code", "decomp": "dec"}[domain]
        kinds = split_kinds(ids, kinds)
        corpus.add(workload, ids[:-1], kinds, half=half, session=rows[i]["cohort"])


def squash(text):
    return re.sub(r"\W+", " ", text).casefold().strip()


def shingles(text, size=8):
    words = squash(text).split()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


class NewsHoldout:
    """The known-wrong story, by topic or by shared text, and the bias reference articles."""

    def __init__(self):
        self.case = json.loads((NEWS / "known_wrong.json").read_text())["request"]["messages"]
        self.story = shingles(self.case[-1]["content"])
        calls = [
            json.loads(x)
            for path in sorted((NEWS / "requests").glob("*.jsonl"))
            for x in path.read_text().split("\n")
            if x
        ]
        self.topics = {
            c["meta"].get("topic") for c in calls if c["request"]["messages"] == self.case
        } - {None}
        if not self.topics:
            raise ValueError("the known-wrong request is not in the sample")
        titles = [squash(json.loads(x)["title"]) for x in BIAS_SET.read_text().split("\n") if x]
        self.titles = [t for t in titles if len(t) >= 20 or (len(t) >= 8 and not t.isascii())]

    def reason(self, meta, messages):
        text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        if meta.get("topic") in self.topics or self.story & shingles(text):
            return "known-wrong story"
        plain = squash(text)
        return "bias reference article" if any(t in plain for t in self.titles) else None


def news_ids(encoder, request):
    messages = [dict(m) for m in request["messages"]]
    messages[0]["response_format"] = request["response_format"]["json_schema"]["schema"]
    thinking = request["reasoning_effort"] != "none"
    return messages, thinking, encoder.ids(messages, thinking)


def reply_ids(encoder, messages, thinking, prompt, content, reasoning=""):
    answer = {"role": "assistant", "content": content}
    if thinking:
        answer["reasoning_content"] = reasoning
    whole = encoder.ids([*messages, answer], thinking)
    if whole[: len(prompt)] != prompt:
        raise ValueError("a rendered reply does not extend its prompt")
    return whole[len(prompt) :]


def add_news(encoder, fit, test):
    """Three calls of every kind first, then rows in proportion to each kind's daily rows."""
    skipped, rows, holdout = Counter(), Counter(), NewsHoldout()
    # The known-wrong story is scored on its own; its workload has no part in the verdict.
    panels = {
        "train": ("news", fit, NEWS_FIT_ROWS),
        "holdout": ("news", test, NEWS_TEST_ROWS),
        "holdout-watercannon": ("newswater", test, NEWS_CASE_ROWS),
    }
    plan = [json.loads(x) for x in (NEWS_SET / "plan.jsonl").read_text().split("\n") if x]
    saved = {}
    for path in (NEWS_SET / "calls").glob("*.json"):
        call = json.loads(path.read_text())
        saved[call["id"]] = call
    # Calls that mention the known-wrong story are held out one by one. The rest of their topic is
    # too, unless the call that links them is a digest of several stories.
    linked = {
        row["stories"][0]
        for row in plan
        if row["split"] == "holdout-watercannon" and len(row["stories"]) == 1
    }
    queues = defaultdict(list)
    for row in plan:
        if row["split"] == "train" and linked & set(row["stories"]):
            skipped["same story as the known-wrong case"] += 1
            continue
        call = saved.get(row["id"])
        if call is None:
            skipped["not collected"] += 1
            continue
        if row["split"] not in panels:
            skipped[row["split"]] += 1
            continue
        reason = holdout.reason(row["meta"], call["request"]["messages"])
        if reason and row["split"] != "holdout-watercannon":
            raise ValueError(f"{row['id']}: {reason} outside its holdout")
        reply = call["response"]
        if reply["error"] or reply["finish_reason"] != "stop":
            skipped["error or cut reply"] += 1
            continue
        if not (call["flags"]["valid_json"] and call["flags"]["matches_schema"]):
            skipped["reply is not valid JSON of its schema"] += 1
            continue
        messages, thinking, prompt = news_ids(encoder, call["request"])
        if len(prompt) != reply["usage"]["prompt_tokens"]:
            skipped["prompt count differs from the API"] += 1
            continue
        answer = reply_ids(
            encoder, messages, thinking, prompt, reply["content"], reply["reasoning"] or ""
        )
        limit = call["flags"]["app_thinking_budget"] if thinking else None
        queues[row["split"], row["label"]].append((row, prompt, answer, limit))
    for split, (workload, panel, budget) in panels.items():
        used, sent = 0, Counter()
        while kinds := [k for (s, k), q in queues.items() if s == split and sent[k] < len(q)]:
            # The kind that is furthest behind its daily number of calls.
            kind = min(
                kinds,
                key=lambda k: (
                    sent[k] >= NEWS_LEAST,
                    sent[k] / queues[split, k][0][0]["daily_weight"],
                ),
            )
            row, prompt, answer, limit = queues[split, kind][sent[kind]]
            sent[kind] += 1
            if used + len(prompt) + len(answer) > budget:
                skipped[f"{split}: over the row budget"] += 1
                continue
            used += len(prompt) + len(answer)
            rows[f"{split}/{kind}"] += 1
            panel.replay(
                workload,
                row["id"].replace(":", "-"),
                prompt,
                [answer],
                " ".join(row["stories"]),
                limit,
            )
    return dict(skipped) | {"calls used": dict(rows)}


def add_news_case(encoder, test):
    request = json.loads((NEWS / "known_wrong.json").read_text())["request"]
    request = dict(request, reasoning_effort="none")
    messages, thinking, prompt = news_ids(encoder, request)
    replies = []
    for path in sorted((CASES / "hosted-news-nothink-20261221").glob("*.json"))[:8]:
        saved = json.loads(path.read_text())
        if saved["finish"] == "stop" and not saved["reasoning_chars"]:
            replies.append(reply_ids(encoder, messages, thinking, prompt, saved["content"]))
    test.replay("newscase", "off", prompt, replies)


def off_messages(body):
    """The hosted route's rendering: no empty `required` list, and json_object as a format block."""
    messages = [dict(m) for m in body["messages"]]
    tools = json.loads(json.dumps(body.get("tools") or []))
    if (tools or body.get("response_format")) and messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": ""})
    for tool in tools:
        if tool["function"]["parameters"].get("required") == []:
            del tool["function"]["parameters"]["required"]
    if tools:
        messages[0]["tools"] = tools
    if body.get("response_format"):
        messages[0]["response_format"] = body["response_format"]
    return messages


def add_off(encoder, fit, test):
    tasks, skipped = defaultdict(list), Counter()
    for path in sorted((OFF / "calls").glob("*.response.json")):
        saved = json.loads(path.read_text())
        body = json.loads(Path(str(path).replace(".response.", ".request.")).read_text())
        reply, usage = saved["response"], saved["response"]["usage"]
        messages = off_messages(body)
        prompt = encoder.ids(messages, False)
        answer = {"role": "assistant", "content": reply["content"]}
        if reply["tool_calls"]:
            answer["tool_calls"] = reply["tool_calls"]
        whole = encoder.ids([*messages, answer], False)
        if len(prompt) != usage["prompt_tokens"] or whole[: len(prompt)] != prompt:
            skipped["prompt count or prefix"] += 1
            continue
        tasks[saved["split"], saved["task"]].append((saved["call"], prompt, whole))
    held = 0
    for (split, task), calls in sorted(tasks.items(), key=lambda t: fraction(t[0][1])):
        longest = max(len(whole) for *_, whole in calls)
        if split == "holdout":
            if held + longest > OFF_TEST_ROWS:
                continue
            held += longest
        calls.sort(key=lambda c: c[0])
        # Whole conversations, longest first; an earlier call that a later one extends is inside it.
        covered = []
        for _, prompt, whole in reversed(calls):
            for ids, native in covered:
                if ids[: len(whole) - 1] == whole[:-1]:
                    native[len(prompt) - 1 : len(whole) - 1] = 1
                    break
            else:
                native = np.zeros(len(whole), np.uint8)
                native[len(prompt) - 1 : len(whole) - 1] = 1
                covered.append((whole, native))
        for i, (ids, native) in enumerate(covered):
            panel = {"train": fit, "holdout": test}[split]
            panel.whole("off", f"{task}-{i}", ids, native, task)
    return dict(skipped)


def add_offdec(fit, test):
    for g in json.loads(OFF_PANEL.read_text())["groups"]:
        if not g["name"].startswith("turn-"):
            continue
        name = g["name"].removeprefix("turn-")
        prompt = np.fromfile(g["prompt"], "<u4")[: g["prompt_length"]].tolist()
        (tail,) = g["continuations"]
        ids = np.fromfile(tail["path"], "<u4")[: tail["length"]].tolist()
        if name not in OFFDEC_FIT + OFFDEC_TEST:
            continue
        panel = test if name in OFFDEC_TEST else fit
        panel.replay("offdec", name, prompt, [ids[len(prompt) :]])
        # The continuation also holds tool results; score only the audited decision rows.
        scored = [{k: p[k] for k in ("pos", "target")} for p in tail["probes"]]
        panel.groups[-1]["continuations"][0]["probes"] = scored


def hosted_tries():
    """func -> the messages of the full model's thinking-off try, up to any edit of its context."""
    out = {}
    with TRIES.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["side"] != "hosted":
                continue
            messages = []
            for line in (FL / row["transcript"]).read_text().split("\n"):
                # The transcript also holds the runner's own output, which is not JSON.
                if line.startswith('{"type":"entry_appended"'):
                    if json.loads(line)["entry"]["type"] in ("context_edit", "custom_message"):
                        break
                elif line.startswith('{"type":"message_end"'):
                    message = json.loads(line)["message"]
                    if message["role"] != "system" or not messages:
                        messages.append(message)
            out[row["func"]] = messages
    return out


def offdec_sequence(encoder, bodies, messages, name, limit):
    """The longest run of whole turns with at most `limit(prompt)` tokens, as (prompt size, ids)."""
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    best = None
    for turn in turns:
        body = bodies[f"{name}|{turn}"]
        rendered = off_messages(body)
        ids = encoder.ids(rendered, False)
        last = max(i for i, m in enumerate(rendered) if m["role"] == "assistant")
        prompt = encoder.ids(rendered[:last], False)
        usage = messages[turn]["usage"]
        if len(prompt) != usage["input"] + usage["cacheRead"] + usage["cacheWrite"]:
            raise ValueError(f"{name}: turn {turn} does not render to the API's prompt size")
        if turn == turns[0]:
            size = len(prompt)
        if len(ids) > limit(size) and best:
            break
        best = size, ids
    return best


def build_offdec(encoder, out):
    tries = hosted_tries()
    fit_ids = "".join(
        encoder.tokenizer.backend_tokenizer.decode(np.fromfile(path, "<u4").tolist())
        for path in sorted(MAIN_CORPUS.glob("*.u32"))
    ).casefold()
    named = {f for f in tries if f.removeprefix("fn_").casefold() in fit_ids}
    if clash := named & set(OFFDEC_TEST + OFFDEC_MORE_TEST):
        raise ValueError(f"a test function occurs in the fit corpus: {sorted(clash)}")
    fit = sorted(set(tries) - named - set(OFFDEC_TEST + OFFDEC_MORE_TEST))
    chosen = (*OFFDEC_MORE_TEST, *fit)
    histories = {
        f"{name}|{turn}": {
            "messages": tries[name][: turn + 1],
            "selected": {k: m[k] for k in ("model", "provider", "api")},
        }
        for name in chosen
        for turn, m in enumerate(tries[name])
        if m["role"] == "assistant"
    }
    done = subprocess.run(
        ["node", str(BODIES)], input=json.dumps(histories), text=True, stdout=subprocess.PIPE,
        check=True,
    )  # fmt: skip
    bodies, summary = json.loads(done.stdout), {}
    for part, names in enumerate((OFFDEC_MORE_TEST[::2], OFFDEC_MORE_TEST[1::2]), 1):
        (out / f"part-{part}/panel/test").mkdir(parents=True)
        test = Panel(out / f"part-{part}/panel/test")
        for name in names:
            size, ids = offdec_sequence(
                encoder, bodies, tries[name], name, lambda size: size + OFFDEC_TAIL
            )
            test.replay("offdec", name, ids[:size], [ids[size:]])
            scored = np.flatnonzero(reply_rows(ids))
            test.groups[-1]["continuations"][0]["probes"] = probes_at(scored[scored >= size], ids)
        summary[f"part-{part}"] = test.write()
    (out / "fit/panel/corpus").mkdir(parents=True)
    corpus = Corpus(out / "fit/panel/corpus")
    for name in fit:
        _, ids = offdec_sequence(encoder, bodies, tries[name], name, lambda _: OFFDEC_FIT_ROWS)
        corpus.add("offdec", ids, row_kinds(ids, reply_rows(ids)), name)
    return summary | {"fit functions": len(fit), "fit": corpus.write()}


def turn_starts(ids):
    """The assistant mark and the row after it that closes thinking: they choose the first token."""
    ids = np.asarray(ids)
    out = ids == ASSISTANT
    out[1:] |= (ids[1:] == THINK_END) & out[:-1]
    return out


def build_starts(corpus):
    """Both sources are finished corpora. The main one is collected already, so only its starts count
    here; they also remain in its `control` kind."""
    for directory, whole in ((OFFDEC_CORPUS, True), (MAIN_CORPUS, False)):
        manifest = json.loads((directory / "manifest.json").read_text())
        names = manifest["classes"] + [None] * (256 - len(manifest["classes"]))
        order = {"offdec": 0, "off": 1}
        chosen = [s for s in manifest["sessions"] if s["workload"] in order]
        for session in sorted(chosen, key=lambda s: order[s["workload"]]):
            ids = np.fromfile(directory / session["tokens"], "<u4")
            old = [names[code] for code in np.fromfile(directory / session["labels"], np.uint8)]
            (half,) = {name.split("/")[2] for name in old if name}
            kinds = np.array([name and name.split("/")[1] for name in old], dtype=object)
            counted = np.array([k is not None for k in kinds])
            if not whole:
                kinds[:] = None
            kinds[turn_starts(ids) & counted] = "start"
            corpus.add(session["workload"], ids, kinds, half=half)


def add_start(test):
    groups = [
        g
        for g in json.loads(OFF_PANEL.read_text())["groups"]
        if g["name"].startswith(START_TEST) and not g["name"].endswith(OFFDEC_FIT)
    ]
    for g in groups[:START]:
        prompt = np.fromfile(g["prompt"], "<u4")[: g["prompt_length"]].tolist()
        test.replay("start", g["name"], prompt)
        test.groups[-1]["probes"] = [{"pos": len(prompt) - 1, "target": CALL_BREAK}]


def add_v4(test):
    sessions = json.loads((V4 / "manifest.json").read_text())["sessions"]
    for workload, picked in (("code", CODE), ("dec", DEC)):
        for i in picked:
            session = sessions[i]
            ids = np.fromfile(V4 / session["tokens"], "<u4")[: session["length"]]
            roles, models = (
                np.fromfile(V4 / f"evidence/{i:04d}.{kind}.u8", np.uint8)
                for kind in ("roles", "models")
            )
            native = (roles != 0) & (models == NATIVE_MODEL)
            test.whole(workload, f"{i:04d}", ids, native[1 : len(ids)])


def add_turn(test):
    groups = [
        g for g in json.loads(TURN_PANEL.read_text())["groups"] if g["name"].startswith("cal")
    ]
    for g in sorted(groups, key=lambda g: fraction(g["name"]))[:TURN]:
        ids = np.fromfile(g["prompt"], "<u4")[: g["prompt_length"]]
        test.whole("turn", g["name"], ids, np.zeros(len(ids), np.uint8))
        test.groups[-1]["probes"] = [{k: p[k] for k in ("pos", "target")} for p in g["probes"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--news", action="store_true")
    only.add_argument("--offdec", action="store_true")
    only.add_argument("--starts", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    if not out.is_relative_to(PRIVATE.resolve()):
        parser.error(f"the panel must stay under {PRIVATE}")
    if args.starts:
        (out / "corpus").mkdir(parents=True)
        corpus = Corpus(out / "corpus")
        build_starts(corpus)
        print(json.dumps(corpus.write(), indent=1))
        return
    if args.offdec:
        print(json.dumps(build_offdec(Encoder(), out), indent=1))
        return
    for name in ("fit", "test", "corpus"):
        (out / name).mkdir(parents=True)
    fit, test, corpus = Panel(out / "fit"), Panel(out / "test"), Corpus(out / "corpus")
    encoder, summary = Encoder(), {}
    if args.news:
        summary["news_skipped"] = add_news(encoder, fit, test)
        corpus.panel(fit, ("news",))
    else:
        add_news_case(encoder, test)
        summary["off_skipped"] = add_off(encoder, fit, test)
        add_offdec(fit, test)
        add_start(test)
        add_v4(test)
        add_turn(test)
        corpus.panel(fit, ("off", "offdec"))
        summary["work_left_out"] = add_work(encoder, corpus)
        add_v4_fit(corpus)
    summary |= {"fit": fit.write(), "test": test.write(), "corpus": corpus.write()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
