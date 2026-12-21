"""Build a private teacher-forced panel from the screen's selected first draws."""

import argparse
import codecs
import hashlib
import importlib.util
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer

ROOT = Path.home() / "ai/deepseek-1214-calib/private/multictx-20261219T2350Z"
SOURCE = Path("/ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214")
ARMS = ("u4n-decomp", "cal1-u4n", "hosted")
WINDOW = 32


def load(path):
    return json.loads(path.read_bytes())


def publish(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def token_readers():
    from stage2_served import ids_by_bytes

    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    added = tokenizer.get_added_tokens_decoder()
    ordered = sorted(tokenizer.get_vocab().items(), key=lambda entry: entry[1])
    if [i for _, i in ordered] != list(range(len(ordered))):
        raise ValueError("noncontiguous tokenizer IDs")
    vocab = ids_by_bytes(
        {"tokens": [s for s, _ in ordered], "token_types": [i not in added for _, i in ordered]}
    )
    spec = importlib.util.spec_from_file_location(
        "pm6_source_encoding", SOURCE / "encoding/encoding.py"
    )
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    return tokenizer, vocab, encoder


def normalize(text):
    return " ".join(re.sub(r"\d+", "#", text).split())


def loop_onset(raw):
    """Locate the second occurrence of a completed S37 line run or paragraph recurrence."""
    # A capture boundary can split a UTF-8 codepoint; malformed internal bytes are an error.
    text = codecs.getincrementaldecoder("utf-8")().decode(raw, final=False)
    matches = []
    for pattern, limit, kind in ((r"\n", 20, "line"), (r"\n[^\S\n]*\n", 10, "paragraph")):
        cursor, prev = 0, None
        hits = defaultdict(list)
        for delimiter in re.finditer(pattern, text):
            body = text[cursor : delimiter.start()]
            key, start = normalize(body), cursor
            cursor = delimiter.end()
            if not key:
                continue
            if kind == "line" and key != prev:
                hits.clear()
            prev = key
            hits[key].append(start + len(body) - len(body.lstrip()))
            if len(hits[key]) == limit:
                matches.append((hits[key][1], kind))
    if not matches:
        return None
    start, kind = min(matches)
    return len(text[:start].encode()), kind


def reasoning(path, vocabulary, tokenizer, hosted, limit, *, witness=False):
    """Read just the initial reasoning segment. Never join across retry or content framing."""
    ids, spans, raw = [], [], bytearray()
    with path.open("rb") as stream:
        for line in stream:
            if not line.startswith(b"data: {"):
                continue
            choices = json.loads(line[6:]).get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("tool_calls") or choice.get("finish_reason"):
                break
            text = delta.get("reasoning_content")
            logprobs = choice.get("logprobs") or {}
            if logprobs.get("content"):
                break
            entries = logprobs.get("reasoning_content") or []
            start = len(raw)
            if hosted:
                if text:
                    raw.extend(text.encode())
                if len(raw) > limit * 8:
                    break
            else:
                if text and not entries:
                    break
                for entry in entries:
                    piece = bytes(entry["bytes"])
                    matches = vocabulary.get(piece, ())
                    if len(matches) != 1:
                        return [], [], b""
                    token = next(iter(matches))
                    if token in (0, 1, 128821, 128822):
                        return ids, spans, bytes(raw)
                    spans.append(len(raw))
                    ids.append(token)
                    raw.extend(piece)
                if len(ids) >= limit:
                    break
            if witness and b"\n" in raw[start:] and loop_onset(raw):
                break
    if hosted:
        text = raw.decode()
        encoded = tokenizer.encode(text, add_special_tokens=False)
        offsets = [0]
        for char in text:
            offsets.append(offsets[-1] + len(char.encode()))
        ids = encoded.ids
        spans = [offsets[a] for a, _ in encoded.offsets]
    return ids[:limit], spans[:limit], bytes(raw)


def capture(row, arm, readers, limit, *, witness=False):
    path = ROOT / "arms" / arm / row["capture_file"]
    tokenizer, vocab, _ = readers
    return reasoning(path, vocab, tokenizer, arm == "hosted", limit, witness=witness)


def prompt_ids(request, readers):
    tokenizer, _, encoder = readers
    messages = request["messages"]
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": ""}, *messages]
    messages[0]["tools"] = request["tools"]
    prompt = encoder.encode_messages(
        messages, "thinking", reasoning_effort=request.get("reasoning_effort")
    )
    return encoder.tokenize_prompt(prompt, SimpleNamespace(backend_tokenizer=tokenizer))


def probes(ids, prompt_length, offset, window):
    return [
        {"pos": i - 1, "target": ids[i], "label": "target"}
        for i in range(prompt_length + offset - window + 1, prompt_length + offset + 1)
    ]


def select(rows, readers):
    # The screen resolves same-seed redraws to the earliest eligible capture; never open other
    # captures. Prefer a B loop and a B control at the same reasoning-token depth.
    for arm in ARMS:
        for row in rows[arm]:
            if not row["loop"] or not row["s37_repetition"]:
                continue
            ids, spans, raw = capture(row, arm, readers, 8192, witness=True)
            found = loop_onset(raw)
            if found is None:
                continue
            onset, kind = found
            offset = max((i for i, byte in enumerate(spans) if byte <= onset), default=-1)
            if not WINDOW <= offset < len(ids) - 1:
                continue
            for control_arm in (arm, *(a for a in ARMS if a != arm)):
                for control in rows[control_arm]:
                    if control["loop"] or control.get("recovery_retried") or control["censored"]:
                        continue
                    length = control.get("reasoning_published") or control["reasoning_tokens"]
                    if length is not None and length <= offset + 1:
                        continue
                    cids, _, _ = capture(control, control_arm, readers, offset + 2)
                    if len(cids) <= offset + 1:
                        continue
                    return offset, kind, [(arm, row, ids), (control_arm, control, cids)]
    raise ValueError("no matched reasoning window")


def prepare(context, base, *, tiny=False):
    readers = token_readers()
    item = next(c for c in load(ROOT / "manifest.json")["contexts"] if c["index"] == context)
    key = item["key"]
    path = ROOT / "contexts" / f"{key}.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("context digest changed")
    rows = {
        arm: sorted(
            (
                r
                for r in load(ROOT / "analysis" / f"{arm}-rows.json")
                if r["context"] == context and r["usable"]
            ),
            key=lambda r: r["sample"],
        )
        for arm in ARMS
    }
    offset, kind, pair = select(rows, readers)
    prompt = prompt_ids(load(path), readers)
    count = next(r["prompt_tokens"] for r in rows["hosted"] if r["prompt_tokens"])
    if len(prompt) != count or prompt[0] != 0 or prompt[-1] != 128821:
        raise ValueError("source template does not match hosted prompt count/framing")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    if tiny:
        prompt, offset, window = [0, 128821], 2, 2
    else:
        window = WINDOW
    group = {
        "name": f"c{context}",
        "replay": True,
        "prompt_length": len(prompt),
        "continuations": [],
    }
    for (arm, row, ids), kind in zip(pair, ("loop", "control"), strict=True):
        sequence = prompt + ids[: offset + 1]
        file = base / f"{kind}.u32"
        np.asarray(sequence, dtype="<u4").tofile(file)
        group["continuations"].append(
            dict(
                name=kind,
                path=str(file),
                length=len(sequence),
                probes=probes(sequence, len(prompt), offset, window),
                draw=arm,
                sample=row["sample"],
                capture_file=row["capture_file"],
            )
        )
    publish(
        base / "panel.json",
        {"groups": [group], "prompt_mode": "source-template", "onset": offset, "criterion": kind},
    )
    return len(prompt), offset, [(arm, row["sample"]) for arm, row, _ in pair]


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=int, choices=(6, 7, 8))
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    base = ROOT / "analysis/pm6" / ("dry" if args.tiny else f"c{args.context}")
    try:
        length, offset, pair = prepare(args.context, base, tiny=args.tiny)
    except Exception as error:
        # Some tokenizer exceptions contain input text. Never forward their messages.
        raise SystemExit(f"panel c{args.context} failed ({type(error).__name__})") from None
    print(f"c{args.context}: prompt={length}, onset={offset}, draws={pair}")


if __name__ == "__main__":
    main()
