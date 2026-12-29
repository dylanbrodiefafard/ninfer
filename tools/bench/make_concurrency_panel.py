#!/usr/bin/env python3
"""Writes a panel of different long-output conversations for run_serve_concurrency.

Sixteen chats that share a prompt route to the same experts and understate a routed-expert cache's
misses. The panel's slots cycle through four kinds (code, tools, document, dialogue), so its first
twelve hold three of each and a C12 run is a prefix of the C16 run. No text appears in two slots.

All text is public: files of this repository at a published revision, and for the dialogues the
essay haystack of its needle fixtures, followed by the public plain-text files of --dialogue-text
where long chats need more than its roughly 250,000 tokens. Every conversation holds --tokens-per-chat tokens of the
checkpoint's Tekken tokenizer (tekken.json), counted over the message text and tool definitions;
the chat template adds a few tokens per message. Same revision, tokenizer and arguments, same file.
"""

from __future__ import annotations

import argparse
import base64
import functools
import json
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
KINDS = ("code", "tools", "document", "dialogue")
SOURCES = {
    "code": (("src/ops", "src/targets/qwen3_6"), (".cu", ".cuh", ".cpp", ".h")),
    "tools": (
        ("src/runtime", "src/core", "src/serve", "src/artifact", "tests"),
        (".cu", ".cpp", ".h"),
    ),
    "document": (("README.md", "docs", "plans", "research"), (".md",)),
    "dialogue": (("examples/cli/messages/long_niah_260k.json",), (".json",)),
}
# The text of one quoted file part, tool result or dialogue turn, in tokens.
PART_TOKENS = 1500
# Template tokens allowed per message when a conversation is fitted to its budget.
MESSAGE_TOKENS = 12

LONG_ANSWER = (
    " Work through every part in order and do not shorten later parts. The complete answer is "
    "expected to exceed 6,000 words; do not stop early, summarize or ask questions."
)
TASKS = {
    "code": (
        (
            "Review the code above function by function. For each one explain its purpose, its "
            "preconditions and its error handling, then write a complete improved version."
        ),
        (
            "Write a complete Python port of the code above with full type annotations, followed by a "
            "unit test for every function."
        ),
        (
            "Write a complete test plan and the C++ test code for every function above, with boundary "
            "cases and an explanation of each expected value."
        ),
        (
            "Document the code above for a new maintainer: one section per function with a worked "
            "example, then list and fix every weakness you find with complete code."
        ),
    ),
    "tools": (
        "Find every place where an error could be lost and write the complete corrected code.",
        (
            "Write a design document of this module with one section per file and the complete code of "
            "a simplified reimplementation."
        ),
        "Trace the ownership of every resource through these files and write complete tests for it.",
        "Write a migration of these files to a coroutine-based interface with the complete code.",
    ),
    "document": (
        "Rewrite the material above as a tutorial with exercises and full solutions.",
        "Translate the material above into German, section by section, without leaving anything out.",
        "Turn the material above into an exam of forty questions with a detailed model answer each.",
        "Write a critical review of the material above that treats every section separately.",
    ),
    "dialogue": (
        (
            "Now write a long dialogue between two people who disagree about each of these passages in "
            "turn, with every argument spelled out."
        ),
        "Now answer each passage with a counter-essay of its own, in the order I sent them.",
        "Now retell each passage as a scene of a novel with continuing characters.",
        "Now write an interview that covers each passage with several questions and full answers.",
    ),
}
READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a range of lines of a repository file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "first_line": {"type": "integer"},
            },
            "required": ["path", "first_line"],
        },
    },
}


def tekken_counter(path: Path) -> Callable[[str], int]:
    """Token counts by the Tekken byte-pair merges over its pretokenizer pattern."""
    import regex  # Unicode classes the standard library's re lacks; needed only to count

    model = json.loads(path.read_text(encoding="utf-8"))
    config = model["config"]
    ordinary = config["default_vocab_size"] - config["default_num_special_tokens"]
    ranks = {
        base64.b64decode(entry["token_bytes"]): entry["rank"] for entry in model["vocab"][:ordinary]
    }
    pattern = regex.compile(config["pattern"])

    @functools.cache
    def word_tokens(word: bytes) -> int:
        parts = [word[i : i + 1] for i in range(len(word))]
        while len(parts) > 1:
            best = min(
                range(len(parts) - 1),
                key=lambda i: ranks.get(parts[i] + parts[i + 1], len(ranks)),
            )
            if parts[best] + parts[best + 1] not in ranks:
                break
            parts[best : best + 2] = [parts[best] + parts[best + 1]]
        return len(parts)

    return lambda text: sum(word_tokens(word.encode()) for word in pattern.findall(text))


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, encoding="utf-8"
    ).stdout


def source_lines(
    kind: str, revision: str, dialogue_texts: Sequence[Path]
) -> Iterator[tuple[str, int, str]]:
    """(path, 1-based line number, line) over a kind's source files in path order.

    The dialogues continue with `dialogue_texts` in the given order."""
    roots, suffixes = SOURCES[kind]
    for path in git("ls-tree", "-r", "--name-only", revision, "--", *roots).splitlines():
        if not path.endswith(suffixes):
            continue
        text = git("show", f"{revision}:{path}")
        if kind == "dialogue":
            # The haystack is the document between the tags of the fixture's user message.
            content = json.loads(text)[-1]["content"]
            text = content.split("<document>", 1)[1].rsplit("</document>", 1)[0]
        for number, line in enumerate(text.splitlines(keepends=True), start=1):
            yield path, number, line
    if kind == "dialogue":
        for file in dialogue_texts:
            text = file.read_text(encoding="utf-8-sig")
            for number, line in enumerate(text.splitlines(keepends=True), start=1):
                yield file.name, number, line


Part = tuple[str, int, str]  # path, first line, text


def take_parts(
    lines: Iterator[tuple[str, int, str]], budget: int, count: Callable[[str], int]
) -> list[Part]:
    """Consumes whole lines worth at most `budget` tokens, cut into parts of one file each."""
    parts: list[Part] = []
    used = part_tokens = 0
    for path, number, line in lines:
        tokens = count(line)
        if used + tokens > budget:
            return parts
        if not parts or parts[-1][0] != path or part_tokens + tokens > PART_TOKENS:
            parts.append((path, number, ""))
            part_tokens = 0
        parts[-1] = (parts[-1][0], parts[-1][1], parts[-1][2] + line)
        used += tokens
        part_tokens += tokens
    raise SystemExit(
        "error: a kind's public sources are too short for this panel (dialogues: --dialogue-text)"
    )


def conversation(kind: str, task: str, parts: Sequence[Part], slot: int) -> list[dict[str, Any]]:
    if kind == "tools":
        paths = list(dict.fromkeys(path for path, _, _ in parts))
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": f"Read these files: {', '.join(paths)}. {task}{LONG_ANSWER} Once you "
                "have read them, call no further tool and write the answer directly.",
            }
        ]
        for index, (path, first, text) in enumerate(parts):
            call_id = f"c{slot:02d}{index:06d}"  # Mistral's nine alphanumeric characters
            arguments = json.dumps({"path": path, "first_line": first})
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "read_file", "arguments": arguments},
                        }
                    ],
                }
            )
            messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
        return messages
    if kind == "dialogue":
        messages = []
        for index, (_, _, text) in enumerate(parts, start=1):
            messages.append({"role": "user", "content": f"Passage {index}:\n\n{text}"})
            messages.append(
                {"role": "assistant", "content": f"I have read passage {index}. Please go on."}
            )
        messages.append({"role": "user", "content": task + LONG_ANSWER})
        return messages
    quoted = "\n".join(f"### {path}, from line {first}\n\n{text}" for path, first, text in parts)
    return [{"role": "user", "content": f"{quoted}\n\n{task}{LONG_ANSWER}"}]


def conversation_tokens(
    messages: Sequence[dict[str, Any]], tools: Any, count: Callable[[str], int]
) -> int:
    total = count(json.dumps(tools)) if tools else 0
    for message in messages:
        total += MESSAGE_TOKENS + count(message["content"])
        total += count(json.dumps(message["tool_calls"])) if "tool_calls" in message else 0
    return total


def build_panel(
    chats: int,
    tokens_per_chat: int,
    revision: str,
    dialogue_texts: Sequence[Path],
    count: Callable[[str], int],
) -> list[dict[str, Any]]:
    streams = {kind: list(source_lines(kind, revision, dialogue_texts)) for kind in KINDS}
    cursors = dict.fromkeys(KINDS, 0)
    slots = []
    for slot in range(chats):
        kind = KINDS[slot % len(KINDS)]
        task = TASKS[kind][slot // len(KINDS) % len(TASKS[kind])]
        tools = [READ_FILE_TOOL] if kind == "tools" else None
        lines = streams[kind][cursors[kind] :]
        budget = tokens_per_chat
        # The wrapping around the text costs a few percent: shrink the text until it fits.
        while True:
            parts = take_parts(iter(lines), budget, count)
            messages = conversation(kind, task, parts, slot)
            total = conversation_tokens(messages, tools, count)
            if total <= tokens_per_chat:
                break
            budget -= total - tokens_per_chat
            if budget <= 0:
                raise SystemExit("error: --tokens-per-chat leaves no room for text")
        cursors[kind] += sum(len(text.splitlines()) for _, _, text in parts)
        entry = {"name": f"{slot:02d}-{kind}", "kind": kind, "tokens": total, "messages": messages}
        if tools:
            entry["tools"] = tools
        slots.append(entry)
    return slots


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer", type=Path, required=True, help="the checkpoint's tekken.json"
    )
    parser.add_argument("--chats", type=int, default=16)
    parser.add_argument("--tokens-per-chat", type=int, required=True)
    parser.add_argument("--revision", default="origin/master", help="published revision to quote")
    parser.add_argument(
        "--dialogue-text",
        type=Path,
        nargs="+",
        default=[],
        help="public UTF-8 text files that extend the dialogue source",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.chats < 1 or args.tokens_per_chat < 1:
        parser.error("--chats and --tokens-per-chat must be positive")
    revision = git("rev-parse", "--verify", f"{args.revision}^{{commit}}").strip()
    slots = build_panel(
        args.chats,
        args.tokens_per_chat,
        revision,
        args.dialogue_text,
        tekken_counter(args.tokenizer),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"revision": revision, "slots": slots}, ensure_ascii=False), encoding="utf-8"
    )
    for slot in slots:
        print(f"{slot['name']}: {slot['tokens']} tokens, {len(slot['messages'])} messages")
    print(f"total: {sum(slot['tokens'] for slot in slots)} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
