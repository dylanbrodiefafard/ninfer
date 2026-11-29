"""Write the DeepSeek-V4.1-Flash frontend fixtures: tokenizer cases, chat encoding and templates.

The normative chat format is the base repository's `encoding/encoding.py` (revision 08c8657f);
token ids come from HF `tokenizers` on the base `tokenizer.json` and must equal the reference
tokenizer built from the GGUF vocabulary. Each conversation is also rendered through the GGUF's
embedded Jinja template and the base repository's `chat_template.jinja` (with `jinja2`, as
llama.cpp's `--jinja` renders it), and the differences from `encoding.py` are recorded (plan Q4).

    python3 -m tools.reference.deepseek_v4_1_flash.make_fixtures \
        --hf-dir DIR_WITH_tokenizer.json_encoding_AND_chat_template.jinja \
        --gguf-dir /home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf \
        --out tests/fixtures/deepseek_v4_1_flash

`encoding.py` is imported from `--hf-dir/encoding` by path; it uses only the standard library.
"""

import argparse
import copy
import importlib.util
import json
import re
from pathlib import Path

from .gguf_read import GGUFModel, coder_shards
from .tokenizer import PRETOKENIZE_PATTERNS, Tokenizer

BASE_REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "The city name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    },
}
SHELL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Run a shell command and return its output",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_s": {"type": "integer"},
                "env": {"type": "object"},
            },
            "required": ["command"],
        },
    },
}
NAMESPACED_TOOL = {
    "type": "function",
    "namespace": {"name": "repo", "description": "Repository tools."},
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}

CODE = 'def fib(n: int) -> int:\n    """Return the n-th Fibonacci number."""\n    a, b = 0, 1\n'
CODE += "    for _ in range(n):\n        a, b = b, a + b\n    return a\n"


def _call(name, arguments, call_id=None, namespace=None):
    call = {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    if call_id is not None:
        call["id"] = call_id
    if namespace is not None:
        call["namespace"] = namespace
    return call


def conversation_cases():
    """Text-only conversations covering the chat format's branches. Each case is an OpenAI-style
    request: messages, optional tools, thinking_mode, reasoning_effort, drop_thinking."""
    sys_msg = {"role": "system", "content": "You are a careful coding assistant."}
    tool_turns = [
        sys_msg,
        {"role": "user", "content": "List the Python files and count their lines."},
        {
            "role": "assistant",
            "reasoning_content": "I should run a shell command.",
            "content": "",
            "tool_calls": [
                _call("run_shell", {"command": "ls *.py | xargs wc -l", "timeout_s": 30}, "call_0")
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "  12 a.py\n  30 b.py\n  42 total"},
    ]
    cases = [
        {
            "name": "single_user_thinking_default_effort",
            "messages": [{"role": "user", "content": "Hi"}],
        },
        {
            "name": "system_user_thinking_effort_50",
            "messages": [
                sys_msg,
                {"role": "user", "content": "Write a function that reverses a list."},
            ],
            "reasoning_effort": 50,
        },
        {
            "name": "effort_alias_low",
            "messages": [sys_msg, {"role": "user", "content": "Explain recursion."}],
            "reasoning_effort": "low",
        },
        {
            "name": "effort_alias_max",
            "messages": [{"role": "user", "content": "Prove that sqrt(2) is irrational."}],
            "reasoning_effort": "max",
        },
        {
            "name": "chat_mode",
            "messages": [sys_msg, {"role": "user", "content": "What does `git rebase -i` do?"}],
            "thinking_mode": "chat",
        },
        {
            "name": "multi_turn_drop_thinking",
            "messages": [
                sys_msg,
                {"role": "user", "content": "Write fib in Python."},
                {
                    "role": "assistant",
                    "reasoning_content": "Iterative is simplest.",
                    "content": CODE,
                },
                {"role": "user", "content": "Now add memoization."},
            ],
            "reasoning_effort": 50,
        },
        {
            "name": "multi_turn_keep_thinking",
            "messages": [
                sys_msg,
                {"role": "user", "content": "Write fib in Python."},
                {
                    "role": "assistant",
                    "reasoning_content": "Iterative is simplest.",
                    "content": CODE,
                },
                {"role": "user", "content": "Now add memoization."},
            ],
            "reasoning_effort": 50,
            "drop_thinking": False,
        },
        {
            "name": "multi_turn_chat_mode",
            "messages": [
                {"role": "user", "content": "Write fib in Python."},
                {"role": "assistant", "content": CODE},
                {"role": "user", "content": "Thanks!"},
            ],
            "thinking_mode": "chat",
        },
        {
            "name": "completed_assistant_turn",
            "messages": [
                {"role": "user", "content": "Say ok."},
                {"role": "assistant", "reasoning_content": "Trivial.", "content": "ok"},
            ],
        },
        {
            "name": "tool_declaration",
            "messages": [sys_msg, {"role": "user", "content": "Weather in Paris?"}],
            "tools": [WEATHER_TOOL],
        },
        {
            "name": "tool_call_and_result",
            "messages": tool_turns,
            "tools": [SHELL_TOOL],
            "reasoning_effort": 50,
        },
        {
            "name": "tool_call_result_final_answer",
            "messages": [
                *tool_turns,
                {
                    "role": "assistant",
                    "reasoning_content": "Sum is 42.",
                    "content": "There are 42 lines in total.",
                },
                {"role": "user", "content": "And the largest file?"},
            ],
            "tools": [SHELL_TOOL],
            "reasoning_effort": 50,
        },
        {
            "name": "parallel_tool_calls",
            "messages": [
                sys_msg,
                {"role": "user", "content": "Weather in Paris and Tokyo, in celsius."},
                {
                    "role": "assistant",
                    "reasoning_content": "Two independent calls.",
                    "content": "",
                    "tool_calls": [
                        _call("get_weather", {"location": "Paris", "unit": "celsius"}, "c1"),
                        _call("get_weather", {"location": "Tokyo", "unit": "celsius"}, "c2"),
                    ],
                },
                {"role": "tool", "tool_call_id": "c2", "content": '{"temp": 18}'},
                {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 11}'},
            ],
            "tools": [WEATHER_TOOL],
            "thinking_mode": "chat",
        },
        {
            "name": "namespaced_tool",
            "messages": [
                sys_msg,
                {"role": "user", "content": "Show me setup.py"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _call("read_file", {"path": "setup.py"}, "r0", namespace="repo")
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "r0",
                    "content": "from setuptools import setup\nsetup()\n",
                },
            ],
            "tools": [NAMESPACED_TOOL],
        },
        {
            "name": "mid_conversation_system",
            "messages": [
                sys_msg,
                {"role": "user", "content": "Use tabs for indentation."},
                {"role": "assistant", "content": "Understood."},
                {"role": "system", "content": "From now on answer in French."},
            ],
            "thinking_mode": "chat",
        },
        {
            "name": "latest_reminder",
            "messages": [
                sys_msg,
                {"role": "latest_reminder", "content": "2026-11-29, en-US"},
                {"role": "user", "content": "What day is it?"},
            ],
        },
        {
            "name": "unicode_and_code",
            "messages": [
                {
                    "role": "user",
                    "content": "翻译成英文：你好，世界\uff01\n```cpp\nint main() { return 0; }\n```\n😀 café",
                },
            ],
            "reasoning_effort": 75,
        },
        {
            "name": "special_token_text_in_content",
            "messages": [
                {"role": "user", "content": "Explain the tokens <think> and </think> literally."}
            ],
            "thinking_mode": "chat",
        },
    ]
    return cases


TOKENIZER_TEXTS = [
    "",
    "Hello, world!",
    "  leading and trailing spaces  ",
    "tabs\tand\nnewlines\r\n\r\n",
    "1234567890 3.14159 -42 1e10 0x7fff",
    "naïve café résumé Ångström",
    "中文分词测试，日本語のテキスト、カタカナ。",
    "😀🚀 emoji 👩‍💻",
    "def f(x):\n    return x**2  # square\n",
    '#include <cstdio>\nint main(){printf("%d\\n", 1<<20);}\n',
    "std::vector<std::pair<int, float>> v; v.emplace_back(1, 2.0f);",
    "    \n        \n\n\n   x",
    "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜><think>ok</think>done<｜end▁of▁sentence｜>",
    '<｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>',
    "a" * 300,
    "!!!???...,,,;;;:::",
    "https://example.com/path?query=1&x=y#frag",
    "\u00a0non-breaking\u2009thin\u3000ideographic spaces",
    "Ελληνικά Кириллица עברית العربية हिन्दी",
]


def _load_encoding(hf_dir: Path):
    spec = importlib.util.spec_from_file_location(
        "ds41_encoding", hf_dir / "encoding" / "encoding.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _encoding_prompt(enc, case):
    messages = copy.deepcopy(case["messages"])
    if case.get("tools"):
        messages[0]["tools"] = copy.deepcopy(case["tools"])
    return enc.encode_messages(
        messages,
        thinking_mode=case.get("thinking_mode", "thinking"),
        drop_thinking=case.get("drop_thinking", True),
        reasoning_effort=case.get("reasoning_effort"),
    )


def _template_messages(messages):
    """OpenAI request messages as llama.cpp hands them to a Jinja template: tool-call arguments
    parsed from JSON strings into objects."""
    out = copy.deepcopy(messages)
    for msg in out:
        for call in msg.get("tool_calls") or []:
            args = call["function"]["arguments"]
            if isinstance(args, str):
                call["function"]["arguments"] = json.loads(args)
    return out


def _render_template(template, case):
    kwargs = {
        "messages": _template_messages(case["messages"]),
        "add_generation_prompt": case["messages"][-1]["role"] != "assistant",
        "thinking_mode": case.get("thinking_mode", "thinking"),
        "drop_thinking": case.get("drop_thinking", True),
        "bos_token": "<｜begin▁of▁sentence｜>",
        "eos_token": "<｜end▁of▁sentence｜>",
    }
    if case.get("tools"):
        kwargs["tools"] = case["tools"]
    if case.get("reasoning_effort") is not None:
        kwargs["reasoning_effort"] = case["reasoning_effort"]
    try:
        return template.render(**kwargs), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def _first_difference(a, b):
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), n)
    return i


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--gguf-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer as HFTokenizer

    model = GGUFModel(coder_shards(args.gguf_dir))
    ref = Tokenizer.from_gguf_metadata(model.metadata)
    hf = HFTokenizer.from_file(str(args.hf_dir / "tokenizer.json"))
    enc = _load_encoding(args.hf_dir)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    templates = {
        "gguf": env.from_string(model.metadata["tokenizer.chat_template"]),
        "base": env.from_string((args.hf_dir / "chat_template.jinja").read_text()),
    }

    tokenizer_json = json.loads((args.hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
    # Compared up to escaping: the JSON holds literal CR, LF and non-ASCII characters where the
    # reference constants use regex escapes.
    escapes = {"\r": r"\r", "\n": r"\n"}
    patterns = [
        "".join(
            escapes.get(c, c if ord(c) < 0x80 else f"\\u{ord(c):04x}")
            for c in step["pattern"]["Regex"]
        )
        for step in tokenizer_json["pre_tokenizer"]["pretokenizers"]
        if step["type"] == "Split"
    ]
    if tokenizer_json.get("normalizer") not in (None, {"type": "Sequence", "normalizers": []}):
        raise SystemExit("tokenizer.json has a normalizer; the reference tokenizer has none")
    if patterns != [p.replace('\\"', '"') for p in PRETOKENIZE_PATTERNS]:
        raise SystemExit(
            "tokenizer.json pre-tokenizer patterns differ from the reference tokenizer"
        )

    def tokens(text):
        ids = hf.encode(text, add_special_tokens=False).ids
        mine = ref.encode(text)
        if ids != mine:
            raise SystemExit(f"reference tokenizer differs from HF tokenizers on {text[:60]!r}")
        return ids

    # Upstream golden cases (text-only ones) must reproduce exactly.
    upstream = []
    for i in (1, 2, 3, 4):
        case = enc.load_cases(str(args.hf_dir / "encoding" / "tests" / f"test_input_{i}.json"))[0]
        prompt, _ = enc.encode_case(case, thinking_mode="chat")
        golden = (args.hf_dir / "encoding" / "tests" / f"test_output_{i}.txt").read_text()
        if prompt != golden:
            raise SystemExit(f"encoding.py does not reproduce its golden test_output_{i}.txt")
        upstream.append(
            {"name": f"upstream_test_{i}", "prompt": prompt, "token_ids": tokens(prompt)}
        )

    def literal_tokens(prompt, case):
        """NInfer's ids for a prompt: client-supplied text never encodes as an added token, so
        each message text that spells one is a literal span. HF cross-checks each run between
        added tokens through its pre-tokenizer and BPE model alone, bypassing added-token
        matching (encode_special_tokens covers only special tokens, and <think> is not one); that
        checks the plain-run BPE, while the span walk below restates the reference's rule."""

        def hf_plain(text):
            pieces = hf.pre_tokenizer.pre_tokenize_str(text)
            return [token.id for piece, _ in pieces for token in hf.model.tokenize(piece)]

        # Each message text that spells an added token is replaced by a marker that cannot occur
        # in framing; rendering the marked case locates every span exactly, and substituting the
        # texts back must reproduce the real prompt. Text dropped by the encoder leaves no span.
        marked = copy.deepcopy(case)
        originals = []
        for message in marked["messages"]:
            for key in ("reasoning_content", "content"):
                text = message.get(key)
                if isinstance(text, str) and ref._added_re.search(text):
                    message[key] = f"\ue000{len(originals)}\ue001"
                    originals.append(text)

        def unspanned(value):
            if isinstance(value, str):
                return ref._added_re.search(value) is not None
            if isinstance(value, dict):
                return any(unspanned(v) for v in value.values())
            if isinstance(value, list):
                return any(unspanned(v) for v in value)
            return False

        if unspanned(marked):
            raise SystemExit(
                f"{case['name']}: added-token text in a client field this oracle does not span"
            )
        rendered = _encoding_prompt(enc, marked)
        spans, rebuilt, cursor = [], [], 0
        for match in re.finditer("\ue000(\\d+)\ue001", rendered):
            rebuilt.append(rendered[cursor : match.start()])
            begin = sum(len(piece) for piece in rebuilt)
            text = originals[int(match.group(1))]
            rebuilt.append(text)
            spans.append((begin, begin + len(text)))
            cursor = match.end()
        rebuilt.append(rendered[cursor:])
        if "".join(rebuilt) != prompt:
            raise SystemExit(f"{case['name']}: marked rendering does not reproduce the prompt")
        if not spans:
            return tokens(prompt), None
        ids = ref.encode(prompt, spans)
        expected, plain, i = [], 0, 0
        while i < len(prompt):
            inside = next((s for s in spans if s[0] <= i < s[1]), None)
            if inside is not None:
                i = inside[1]
                continue
            limit = min([s[0] for s in spans if s[0] > i] + [len(prompt)])
            m = ref._added_re.match(prompt, i, limit)
            if m is None:
                i += 1
                continue
            if i > plain:
                expected.extend(hf_plain(prompt[plain:i]))
            expected.append(ref.added[m.group()])
            plain = i = m.end()
        if plain < len(prompt):
            expected.extend(hf_plain(prompt[plain:]))
        if ids != expected:
            raise SystemExit(f"{case['name']}: literal reference ids differ from HF tokenizers")
        note = (
            "Client text is literal in NInfer: it never encodes as an added token, unlike "
            "encoding.py prompts tokenized by HF, which turn it into control tokens "
            f"{tokens(prompt)}. Framing tokens are unchanged."
        )
        return ids, note

    chat = []
    comparison = []
    for case in conversation_cases():
        prompt = _encoding_prompt(enc, case)
        ids, note = literal_tokens(prompt, case)
        request = {k: v for k, v in case.items() if k != "name"}
        entry = {"name": case["name"], "request": request, "prompt": prompt, "token_ids": ids}
        if note is not None:
            entry["note"] = note
        chat.append(entry)
        ids = tokens(prompt)
        row = {"name": case["name"]}
        for label, template in templates.items():
            rendered, error = _render_template(template, case)
            if error is not None:
                row[label] = {"equal": False, "error": error}
                continue
            r_ids = tokens(rendered)
            entry = {"equal_text": rendered == prompt, "equal_tokens": r_ids == ids}
            if rendered != prompt:
                i = _first_difference(prompt, rendered)
                entry["first_char_difference"] = i
                entry["encoding_py"] = prompt[max(0, i - 40) : i + 80]
                entry["template"] = rendered[max(0, i - 40) : i + 80]
            row[label] = entry
        comparison.append(row)

    tokenizer_cases = [{"text": t, "token_ids": tokens(t)} for t in TOKENIZER_TEXTS]

    args.out.mkdir(parents=True, exist_ok=True)
    provenance = {
        "base_repository": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "base_revision": BASE_REVISION,
        "gguf": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF (IQ2_XXS shards, embedded template)",
        "generator": "tools/reference/deepseek_v4_1_flash/make_fixtures.py",
    }

    def write(name, payload):
        text = json.dumps({"provenance": provenance, **payload}, ensure_ascii=False, indent=1)
        (args.out / name).write_text(text + "\n", encoding="utf-8")

    write("tokenizer_cases.json", {"cases": tokenizer_cases})
    write("chat_encoding.json", {"upstream_golden": upstream, "cases": chat})
    write("template_comparison.json", {"cases": comparison})
    same = sum(1 for r in comparison for k in templates if r[k].get("equal_tokens"))
    print(
        f"{len(chat)} cases; template rows token-equal to encoding.py: {same}/{len(comparison) * len(templates)}"
    )
    for row in comparison:
        for label in templates:
            if not row[label].get("equal_tokens"):
                print(f"  {row['name']} [{label}]: {row[label].get('error') or 'differs'}")


if __name__ == "__main__":
    main()
