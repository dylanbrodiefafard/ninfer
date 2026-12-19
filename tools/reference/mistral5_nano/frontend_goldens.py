"""Writes the Mistral 5 Nano frontend goldens (tests/fixtures/frontend/mistral5_goldens.json):
token IDs from mistral_common's Tekken v15 tokenizer and chat encoder for plain texts that exercise
the pre-tokenizer pattern, and for chat requests that exercise the prompt layout (system turns,
the model-settings block at each reasoning effort, assistant reasoning and multi-turn history).

Each text case is {"name", "text", "ids"} (encoded without BOS or EOS); each chat case is
{"name", "messages", "reasoning_effort", "ids"}, a message being {"role", "content"} with an
optional assistant "reasoning"."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest, ReasoningEffort
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

TEXTS = {
    "ascii_prose": "The quick brown fox jumps over the lazy dog.",
    "case_runs": "HelloWorld HTTPServer iPhone ABCdef XMLHttpRequest camelCaseName",
    "digits": "1 12 123 1234 12345 123456 1234567 3.14159 2026-12-19 v15",
    "punctuation": "Wait... what?! (yes) [no] {maybe} a/b/c\n//comment\n#include <x>",
    "whitespace": "a  b   c\tdone\n\nnext  \n   indented\r\nwindows   \n\n\n  trailing   ",
    "code": "def f(x):\n    return x ** 2  # square\n\nprint(f(3))\n",
    "contractions": "don't can't I'm we'll they've it's DON'T",
    "unicode": "naïve café Ünïcödé 東京タワー Привет мир 😀👍🏽 e\u0301 \u00a0nbsp",
    "marks": "\u0301alone x\u0300\u0301y \u093f\u0915",
    "special_text": "literal [INST] and </s> and [THINK] text",
    "mixed_scripts": "abc東京def 123東京 ﾊﾝｶｸ \uff21\uff22\uff23",
    "leading_space_words": " leading space and  double",
    "empty_like": " ",
}

CHATS = [
    {
        "name": "user_default_effort",
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
        "reasoning_effort": None,
    },
    {
        "name": "user_low",
        "messages": [{"role": "user", "content": "Write a haiku about rain."}],
        "reasoning_effort": "low",
    },
    {
        "name": "user_max",
        "messages": [{"role": "user", "content": "Prove that sqrt(2) is irrational."}],
        "reasoning_effort": "max",
    },
    {
        "name": "system_user",
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Name three primes."},
        ],
        "reasoning_effort": "high",
    },
    {
        "name": "multi_turn_reasoning",
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Hi!"},
            {
                "role": "assistant",
                "reasoning": "The user greets me. I should greet back.",
                "content": "Hello! How can I help?",
            },
            {"role": "user", "content": "Tell me a joke."},
        ],
        "reasoning_effort": "high",
    },
    {
        "name": "multi_turn_plain_assistant",
        "messages": [
            {"role": "user", "content": "Say yes."},
            {"role": "assistant", "content": "Yes."},
            {"role": "user", "content": "Say no."},
        ],
        "reasoning_effort": "low",
    },
    {
        "name": "literal_control_text",
        "messages": [{"role": "user", "content": "Explain [INST] and [/INST] tokens. </s>"}],
        "reasoning_effort": "low",
    },
    {
        "name": "unicode_code_user",
        "messages": [
            {
                "role": "user",
                "content": "東京 code:\n```py\nx = 1234567\nprint('héllo')\n```\n  end  ",
            }
        ],
        "reasoning_effort": "high",
    },
    {
        "name": "system_after_user",
        "messages": [
            {"role": "user", "content": "First."},
            {"role": "system", "content": "Now answer in French."},
            {"role": "user", "content": "Second."},
        ],
        "reasoning_effort": "low",
    },
]


def chat_message(message: dict):
    role = message["role"]
    if role == "system":
        return SystemMessage(content=message["content"])
    if role == "user":
        return UserMessage(content=message["content"])
    if role == "assistant":
        chunks = []
        if message.get("reasoning"):
            chunks.append(ThinkChunk(thinking=message["reasoning"], closed=True))
        chunks.append(TextChunk(text=message["content"]))
        return AssistantMessage(content=chunks)
    raise ValueError(f"unsupported role {role}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="directory holding tekken.json"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = MistralTokenizer.from_file(str(args.checkpoint / "tekken.json"))
    raw = tokenizer.instruct_tokenizer.tokenizer
    texts = [
        {"name": name, "text": text, "ids": raw.encode(text, bos=False, eos=False)}
        for name, text in TEXTS.items()
    ]
    chats = []
    for case in CHATS:
        effort = case["reasoning_effort"]
        request = ChatCompletionRequest(
            messages=[chat_message(message) for message in case["messages"]],
            reasoning_effort=None if effort is None else ReasoningEffort(effort),
        )
        chats.append({**case, "ids": tokenizer.encode_chat_completion(request).tokens})
    args.out.write_text(
        json.dumps({"texts": texts, "chats": chats}, ensure_ascii=False, indent=1) + "\n"
    )
    print(f"{len(texts)} texts, {len(chats)} chats")


if __name__ == "__main__":
    main()
