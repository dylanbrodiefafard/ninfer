"""Chat and agent prompts for the Mistral 5 Nano routed-expert placement prior.

Writes one Tekken v15 prompt per workload class to OUT/<name>.i32, encoded with mistral_common at
the model's default reasoning effort (high): a coding question, an explanation, a reasoning
problem, a JSON extraction, a long-document summary over repository documentation, and an agent
turn with tool definitions and two earlier tool calls with their results. The driver decodes each
greedily with --route-counts, and tools/convert/mistral5_nano/generate_expert_placement_prior.py
compiles the summed counts. See README.md for the commands.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest, ReasoningEffort
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

_REPO = Path(__file__).resolve().parents[3]

_AGENT_SYSTEM = (
    "You are a coding agent working in a C++/CUDA repository. Use the tools to inspect and change "
    "files, run commands, and verify your work before you answer."
)

_TOOLS = [
    Tool(
        function=Function(
            name="bash",
            description="Run a shell command in the repository and return its output.",
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        )
    ),
    Tool(
        function=Function(
            name="read_file",
            description="Return the contents of a file, optionally a line range.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        )
    ),
    Tool(
        function=Function(
            name="edit_file",
            description="Replace one exact occurrence of old_text with new_text in a file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        )
    ),
]


def _documentation(tokens: int, tokenizer: MistralTokenizer) -> str:
    """About `tokens` tokens of the tracked maintainer documentation, whole lines."""
    files = subprocess.run(
        ["git", "ls-files", "docs/maintainer"],
        cwd=_REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    raw = tokenizer.instruct_tokenizer.tokenizer
    lines: list[str] = []
    total = 0
    for name in sorted(files):
        if not name.endswith(".md"):
            continue
        for line in (_REPO / name).read_text(encoding="utf-8").splitlines():
            total += len(raw.encode(line + "\n", bos=False, eos=False))
            if total > tokens:
                return "\n".join(lines)
            lines.append(line)
    return "\n".join(lines)


def _agent_messages() -> list:
    source = (_REPO / "src/core/arena.h").read_text(encoding="utf-8")
    read = ToolCall(
        id="a1b2c3d4e",
        function=FunctionCall(name="read_file", arguments=json.dumps({"path": "src/core/arena.h"})),
    )
    pattern = "align_up|WorkspaceArena"
    grep = ToolCall(
        id="f5g6h7i8j",
        function=FunctionCall(
            name="bash", arguments=json.dumps({"command": f"git grep -nE '{pattern}' src tests"})
        ),
    )
    matches = subprocess.run(
        ["git", "grep", "-nE", pattern, "src", "tests"],
        cwd=_REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return [
        SystemMessage(content=_AGENT_SYSTEM),
        UserMessage(
            content="The workspace arena should reject an allocation whose byte size overflows "
            "when it is aligned. Find where sizes are aligned, add the check with a clear error, "
            "and tell me which test to extend."
        ),
        AssistantMessage(content=None, tool_calls=[read]),
        ToolMessage(content=source, tool_call_id=read.id, name="read_file"),
        AssistantMessage(content=None, tool_calls=[grep]),
        ToolMessage(content="\n".join(matches[:240]), tool_call_id=grep.id, name="bash"),
    ]


def _requests(tokenizer: MistralTokenizer) -> dict[str, ChatCompletionRequest]:
    user = {
        "code": "Write a C++20 thread-safe bounded multi-producer multi-consumer queue with "
        "blocking push and pop, a try_pop with a timeout, and a close() that wakes every waiter. "
        "Explain the memory-ordering choices and add a small usage example.",
        "explain": "Explain how a log-structured merge tree works, why writes are fast and reads "
        "need compaction and Bloom filters, and when a B-tree is the better choice. Use a "
        "concrete example with numbers.",
        "reasoning": "A tank holds 1200 litres. Pipe A fills it in 6 hours, pipe B in 8 hours, "
        "and a drain empties a full tank in 12 hours. Starting empty with A and B open, the drain "
        "opens after 2 hours and B closes after 3 more hours. When is the tank full? Show every "
        "step and check the answer.",
        "json": "Extract every person, organization, date and amount from this text as JSON "
        'with keys "people", "organizations", "dates" and "amounts": On 3 March 2026 Dana '
        "Ortiz of Halvard Logistics signed a $4.2 million contract with Nordlicht GmbH, "
        "represented by Felix Brandt, to run until 31 December 2028; a $350,000 penalty applies "
        "after 14 days of delay, as counsel Mei Tanaka confirmed on 9 March.",
    }
    requests = {
        name: ChatCompletionRequest(
            messages=[UserMessage(content=text)], reasoning_effort=ReasoningEffort.high
        )
        for name, text in user.items()
    }
    requests["summary"] = ChatCompletionRequest(
        messages=[
            UserMessage(
                content=_documentation(8000, tokenizer)
                + "\n\nSummarize the design rules above for a new contributor: the main "
                "components, who owns what, and the five rules they are most likely to break."
            )
        ],
        reasoning_effort=ReasoningEffort.high,
    )
    requests["agent"] = ChatCompletionRequest(
        messages=_agent_messages(), tools=_TOOLS, reasoning_effort=ReasoningEffort.high
    )
    return requests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="holds tekken.json")
    parser.add_argument("--out", type=Path, required=True, help="directory for <name>.i32")
    args = parser.parse_args()
    tokenizer = MistralTokenizer.from_file(str(args.checkpoint / "tekken.json"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, request in _requests(tokenizer).items():
        tokens = tokenizer.encode_chat_completion(request).tokens
        np.asarray(tokens, dtype=np.int32).tofile(args.out / f"{name}.i32")
        print(f"{name}: {len(tokens)} tokens")


if __name__ == "__main__":
    main()
