"""Build the candidate-4 fit and held-out panels for the layer-streamed reference (CPU only).

Fit groups collect the full model's routes; held-out groups score arms. A group is one prompt, with
optional continuations. Replay groups follow the served prefill: layers 0-19 run every prompt row,
layers 20-39 only its last 128 rows and every continuation row. Other groups run every row at every
layer, because their prompt contains earlier native replies that serving decoded.

`labels` (one byte per row) marks a row that predicts a token of a native reply. Continuation rows
and the last prompt row of a replay group are always such rows.

Workloads
  news     rebuilt News app requests, split by story; the known-wrong story and every request that
           contains a bias reference title or the known-wrong story's text are left out. Replies are
           read from --news-replies (one JSON object per line: id, reasoning, content), when given.
  newscase the known-wrong request with replies from the hosted full model (held-out only)
  off      hosted thinking-off calls, by the set's own train and holdout tasks
  offdec   hosted thinking-off decompilation tries, three for fit and two held out
  start    the first token of a turn, thinking off, on our exact first decompilation prompts
           (held-out only): the target is "\\n\\n", which opens a tool call; anything else is prose
  code, dec  the audited v4 holdout sessions (held-out only: v4 routes already cover the fit)
  turn     turn-control decision rows of the ATTR/c3 calibration contexts (held-out guardrail)

Everything written here holds private text and stays under the private directory.
usage: inputs.py OUT_DIR [--news-replies FILE]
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
OFF = PRIVATE / "hosted-off-set-20261221"
OFF_PANEL = PRIVATE / "fl-thinking-off-20261221/panel-served/manifest.json"
V4 = PRIVATE / "corrected-calib-1214-v4/evaluation"
V4_FIT = PRIVATE / "corrected-calib-1214-v4/calibration/manifest.json"
TURN_PANEL = PRIVATE / "c3-tests-20261219-173141/panel/manifest.json"
BIAS_SET = Path("/ssdpool2nvme/local_llm/news_article_summarizer_9000/evals/bias/set_v1.jsonl")
CASES = Path("/ssdpool2nvme/local_llm/ninfer-dylan/out/sol/quality-cases")
SERVED_EFFORT = 50  # The server's default when a request names no effort.
NATIVE_MODEL = 5  # The v4 evidence sidecar's code for native DeepSeek text.
WORK = PRIVATE / "pi-sessions-20261221"
BODIES = Path(__file__).resolve().parents[1] / "news-score/off_bodies.mjs"
NEWS_FIT_ROWS, NEWS_TEST_ROWS = 300_000, 24_000
WORK_ROWS, CHAT_SESSION_ROWS = 160_000, 16_000
EOS = 1
ASSISTANT = 128804
CONTEXT_COHORTS = {"chat_context", "valcraft_context"}  # v4 sessions without a native reply.
MIN_CALLS = 3  # Rare request kinds still get this many calls.
PROBES = 128  # Scored rows per group.
CODE = (6, 12, 20, 26, 27)
DEC = (42, 50)
OFFDEC_FIT = ("fn_00325204", "fn_001B8628", "fn_004006E0")
OFFDEC_TEST = ("fn_002A5AC8", "fn_0020AFC8")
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

    def replay(self, workload, name, prompt, replies=(), key=None):
        """A served request: replay prefill, then each native reply as decode."""
        name = f"{workload}-{name}"
        groups = {
            "name": name,
            "workload": workload,
            "cluster": key or name,
            "prompt": self.save(name, prompt),
            "prompt_length": len(prompt),
            "replay": True,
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
                    "probes": probes_at(range(len(prompt), len(ids) - 1), ids),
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

    def add(self, workload, ids, labels, key=""):
        """`labels` holds class codes already, or marks the rows that predict a reply. `key` puts
        all sequences of one task or story into the same half."""
        stem = f"{len(self.sessions):04d}"
        if labels.dtype == bool:
            half = "AB"[fraction("half " + key) < 0.5]
            reply, context = (
                self.code(f"{workload}/{kind}/{half}") for kind in ("reply", "context")
            )
            labels = np.where(labels, reply, context)
        np.asarray(ids, "<u4").tofile(self.out / f"{stem}.u32")
        labels.astype(np.uint8).tofile(self.out / f"{stem}.labels.u8")
        self.sessions.append(
            {"tokens": f"{stem}.u32", "labels": f"{stem}.labels.u8", "length": len(ids),
             "workload": workload}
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
                        # Only a News call with a reply ends in full-model text.
                        reply[size - 1 : -1] = len(ids) > size
                    self.add(workload, ids, reply, g["cluster"])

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
        corpus.add("work", ids, reply, name)
    return skipped


def add_v4_fit(corpus):
    """The audited v4 fit with its own row classes; sessions without a native reply come last."""
    fit = calibration_input(V4_FIT)
    rows = json.loads(V4_FIT.read_text())["sessions"]
    table = np.full(256, Corpus.IGNORED, np.uint8)
    for label in np.unique(fit.labels).tolist():
        half, group = divmod(label, len(FULL_GROUPS))
        if label == REPLAY_ONLY or FULL_GROUPS[group] == "excluded_foreign":
            continue
        domain, role = FULL_GROUPS[group].split("/")
        workload = {"work": "code", "decomp": "dec"}[domain]
        kind = "context" if role == "context" else "reply"
        table[label] = corpus.code(f"{workload}/{kind}/{'AB'[half]}")
    order = sorted(range(len(rows)), key=lambda i: rows[i]["cohort"] in CONTEXT_COHORTS)
    for i in order:
        session = fit.sessions[i]
        ids = np.fromfile(session.path, "<u4")[: session.length]
        span = fit.labels[session.offset : session.offset + session.length]
        corpus.add(rows[i]["cohort"], ids, table[span])


def squash(text):
    return re.sub(r"\W+", " ", text).casefold().strip()


def shingles(text, size=8):
    words = squash(text).split()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def news_weights():
    """Calls per day by kind: two normal days plus two backfilled ones, so divide by four."""
    weights = {}
    with (NEWS / "daily_counts.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["kind"] == "ok":
                weights[row["label"]] = (int(row["2026-12-18"]) + int(row["2026-12-20"])) / 4
    return weights


def news_requests():
    case = json.loads((NEWS / "known_wrong.json").read_text())["request"]["messages"]
    story = shingles(case[-1]["content"])
    titles = [squash(json.loads(x)["title"]) for x in BIAS_SET.read_text().split("\n") if x]
    titles = [t for t in titles if len(t) >= 20 or (len(t) >= 8 and not t.isascii())]
    calls = [
        json.loads(x)
        for path in sorted((NEWS / "requests").glob("*.jsonl"))
        for x in path.read_text().split("\n")
        if x
    ]
    blocked = {c["meta"].get("topic") for c in calls if c["request"]["messages"] == case} - {None}
    kept, dropped = [], Counter()
    for call in calls:
        text = "\n".join(m["content"] for m in call["request"]["messages"] if m["role"] == "user")
        plain = squash(text)
        if call["meta"].get("topic") in blocked or story & shingles(text):
            dropped["known-wrong story"] += 1
        elif any(t in plain for t in titles):
            dropped["bias reference article"] += 1
        else:
            kept.append(call)
    if not blocked:
        raise ValueError("the known-wrong request is not in the sample")
    return kept, dict(dropped)


def news_ids(encoder, request):
    messages = [dict(m) for m in request["messages"]]
    if messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": ""})
    messages[0]["response_format"] = request["response_format"]["json_schema"]["schema"]
    kwargs = request.get("chat_template_kwargs") or {}
    thinking = kwargs.get("enable_thinking", True)
    prompt = encoder.ids(messages, thinking)
    return messages, thinking, prompt


def reply_ids(encoder, messages, thinking, prompt, content, reasoning=""):
    answer = {"role": "assistant", "content": content}
    if thinking:
        answer["reasoning_content"] = reasoning
    whole = encoder.ids([*messages, answer], thinking)
    if whole[: len(prompt)] != prompt:
        raise ValueError("a rendered reply does not extend its prompt")
    return whole[len(prompt) :]


def add_news(encoder, fit, test, replies):
    """Rows follow daily tokens per kind; stories, not calls, are split between the panels."""
    calls, dropped = news_requests()
    weights, kinds = news_weights(), defaultdict(list)
    for call in calls:
        topic = call["meta"].get("topic")
        user = call["request"]["messages"][-1]["content"]
        story = topic or squash(user)[:200]
        rendered = news_ids(encoder, call["request"])
        kinds[call["label"]].append((fraction(story), story, call, rendered))
    daily = {k: weights.get(k, 0) * np.mean([len(r[2]) for *_, r in v]) for k, v in kinds.items()}
    total, counts = sum(daily.values()), Counter()
    for kind, entries in sorted(kinds.items()):
        entries.sort(key=lambda e: (e[0], e[2]["id"]))
        for panel, budget, chosen in (
            (test, NEWS_TEST_ROWS, [e for e in entries if e[0] < 0.25]),
            (fit, NEWS_FIT_ROWS, [e for e in entries if e[0] >= 0.25]),
        ):
            rows, least = 0, MIN_CALLS if panel is fit else 1
            for i, (_, story, call, (messages, thinking, prompt)) in enumerate(chosen):
                if i >= least and rows >= budget * daily[kind] / total:
                    break
                saved = replies.get(call["id"])
                if panel is test and not saved:
                    counts["held out, waiting for a", False] += 1
                    rows += len(prompt)
                    continue
                found = (
                    [reply_ids(encoder, messages, thinking, prompt, saved["content"],
                               saved.get("reasoning") or "")]
                    if saved
                    else []
                )  # fmt: skip
                name = call["id"].replace(":", "-")
                panel.replay(
                    "news", name, prompt, found, hashlib.sha256(story.encode()).hexdigest()
                )
                rows += len(prompt)
                counts["fit" if panel is fit else "test", bool(found)] += 1
    return dropped, {f"{a} {'with' if b else 'without'} reply": n for (a, b), n in counts.items()}


def add_news_case(encoder, test):
    request = json.loads((NEWS / "known_wrong.json").read_text())["request"]
    request = dict(request, chat_template_kwargs={"enable_thinking": False})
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


def add_start(test):
    groups = [
        g for g in json.loads(OFF_PANEL.read_text())["groups"] if g["name"].startswith(START_TEST)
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
    parser.add_argument("--news-replies", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    if not out.is_relative_to(PRIVATE.resolve()):
        parser.error(f"the panel must stay under {PRIVATE}")
    replies = {}
    if args.news_replies:
        for line in filter(None, args.news_replies.read_text().split("\n")):
            saved = json.loads(line)
            replies[saved["id"]] = saved
    panels = []
    for name in ("fit", "test"):
        (out / name).mkdir(parents=True)
        panels.append(Panel(out / name))
    fit, test = panels
    encoder = Encoder()
    summary = dict(zip(("news_left_out", "news_calls"), add_news(encoder, fit, test, replies),
                       strict=True))  # fmt: skip
    add_news_case(encoder, test)
    summary["off_skipped"] = add_off(encoder, fit, test)
    add_offdec(fit, test)
    add_start(test)
    add_v4(test)
    add_turn(test)
    (out / "corpus").mkdir()
    corpus = Corpus(out / "corpus")
    corpus.panel(fit, ("off", "offdec", "news"))
    summary["work_left_out"] = add_work(encoder, corpus)
    add_v4_fit(corpus)
    summary |= {"fit": fit.write(), "test": test.write(), "corpus": corpus.write()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
