"""Join Pi turns to a private 1214 production capture and prepare CPU attribution inputs."""

import argparse
import functools
import importlib.util
import json
import os
import re
import struct
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from common import broken_call, tool_call_valid
from signals import cycle, text_signals

CHAT = "openai_chat_completions"
TERMINALS = {"request_done", "request_error", "request_rejected"}
CONSOLE_RECOVERY = re.compile(r"\[req (\d+)\] recovery event=(\w+) cause=(\w+) attempts=(\d+)")


class InputError(Exception):
    """Only static, non-sensitive diagnostic codes may be reported."""


@dataclass
class Request:
    key: tuple[str, int]
    first_event_ms: int
    prepare: dict = field(default_factory=dict)
    start: dict = field(default_factory=dict)
    terminal: dict = field(default_factory=dict)
    recovery: list = field(default_factory=list)
    grammar_events: int = 0

    @property
    def meta(self):
        return (
            self.prepare.get("request", {})
            | self.start.get("request", {})
            | self.terminal.get("request", {})
        )

    @property
    def response_id(self):
        return self.meta.get("response_id")

    @property
    def submitted(self):
        return (self.prepare or self.start or self.terminal).get(
            "timestamp_unix_ms", self.first_event_ms
        )


def json_lines(path):
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except (ValueError, UnicodeError):
                if line.endswith(b"\n"):
                    raise InputError("malformed complete JSONL record") from None
                # The server may still be writing the last record.


def read_capture(directory):
    requests, servers = {}, {}
    for record in json_lines(directory / "request.jsonl"):
        event, server = record["event"], record["server_instance_id"]
        if event == "server_start":
            servers[server] = record
        if event not in TERMINALS | {
            "request_prepare",
            "request_start",
            "recovery",
            "tool_grammar",
        }:
            continue
        context = record["request"]
        key = server, context.get("request_id", context.get("id"))
        request = requests.setdefault(key, Request(key, record["timestamp_unix_ms"]))
        if event == "recovery":
            request.recovery.append(
                {
                    k: v
                    for k, v in record.items()
                    if k
                    not in {
                        "event",
                        "request",
                        "server_instance_id",
                        "schema_version",
                        "artifact_type",
                    }
                }
                | {"source": "jsonl"}
            )
        elif event == "tool_grammar":
            request.grammar_events += 1
        else:
            attr = {"request_prepare": "prepare", "request_start": "start"}.get(event, "terminal")
            if getattr(request, attr):
                raise InputError("duplicate request state in capture")
            setattr(request, attr, record)

    # The console has no process identity. Only recover missing event multiplicities in a
    # single-process capture, and do not treat identical kind/cause pairs as unique events.
    instances = set(servers) | {key[0] for key in requests}
    console = directory / "console.log"
    if len(instances) == 1 and console.exists():
        (instance,) = instances
        pending = {
            key: Counter((e["kind"], e["cause"], e["attempts"]) for e in request.recovery)
            for key, request in requests.items()
        }
        with console.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                hit = CONSOLE_RECOVERY.search(line)
                if not hit:
                    continue
                request_id, kind, cause, attempts = hit.groups()
                key = instance, int(request_id)
                if key not in requests:
                    continue
                signature = kind, cause, int(attempts)
                if pending[key][signature]:
                    pending[key][signature] -= 1
                else:
                    requests[key].recovery.append(
                        dict(kind=kind, cause=cause, attempts=int(attempts), source="console")
                    )
    return list(requests.values()), servers


def shape_matches(request, turn):
    if turn.get("projection_failed"):
        return False
    meta = request.meta
    if meta.get("message_count") != turn["count"] or meta.get("tool_count") != len(
        turn["tool_names"]
    ):
        return False
    client = meta.get("client")
    if not client:
        return False
    system_hash = (client.get("system_instruction") or {}).get("hash64")
    # Header truncation preserves prompt metadata; a wholly omitted client context has
    # the same truncation flag but contains neither the instruction nor any tool names.
    if client.get("truncated") and system_hash is None and not client.get("tool_names"):
        return False
    if system_hash != turn["system_hash"]:
        return False
    # Request logging sorts and bounds this field, without changing the total tool count.
    names = sorted(turn["tool_names"])[:12]
    return client.get("tool_names") == [
        name if len(name) <= 48 else name[:45] + "..." for name in names
    ]


def pair(requests, turns, window_ms):
    """Pin unique response IDs, then accept only mutual singleton metadata matches."""
    eligible = [r for r in requests if r.meta.get("protocol") == CHAT]
    by_response, by_turn_response = defaultdict(list), defaultdict(list)
    for request in eligible:
        if request.response_id:
            by_response[request.response_id].append(request)
    for i, turn in enumerate(turns):
        if turn.get("response_id"):
            by_turn_response[turn["response_id"]].append(i)
    matches, used, status = {}, set(), {}
    for response_id in by_response.keys() & by_turn_response.keys():
        candidates, indices = by_response[response_id], by_turn_response[response_id]
        used.update(indices)
        if len(candidates) == len(indices) == 1:
            matches[candidates[0].key] = (indices[0], "response_id")
        else:
            status.update((r.key, "ambiguous_response_id") for r in candidates)
    edges, degree = {}, Counter()
    for request in eligible:
        if request.key in matches or request.key in status:
            continue
        candidates = [
            i
            for i, turn in enumerate(turns)
            if i not in used
            and not (turn.get("response_id") and request.response_id)
            and isinstance(turn.get("timestamp"), int)
            and abs(turn["timestamp"] - request.submitted) <= window_ms
            and shape_matches(request, turn)
        ]
        edges[request.key] = candidates
        degree.update(candidates)
    for key, indices in edges.items():
        if len(indices) == 1 and degree[indices[0]] == 1:
            matches[key] = (indices[0], "time_and_metadata")
        else:
            status[key] = "ambiguous_metadata" if indices else "unmatched"
    return matches, status


def wire_finish(request):
    terminal = request.terminal
    result = terminal.get("result", {})
    if result.get("tool_call_count"):
        return "tool_calls"
    if result.get("stop_cause") == "length":
        return "length"
    if result.get("finish_reason") in {"stop_token", "stop_string"}:
        return "stop"
    return "error" if terminal.get("event") == "request_error" else None


def observe(request, turn, tokenizer):
    result = request.terminal.get("result", {})
    recovery = request.terminal.get("recovery", {})
    finish = wire_finish(request)
    length = result.get("stop_cause") == "length"
    recovering = bool(
        request.recovery
        or any(
            recovery.get(k)
            for k in ("attempts", "cycle_exclusions", "framing_repairs", "tool_free_retry")
        )
    )
    row = dict(
        finish=finish,
        length_cut=length,
        leak=True if finish == "length" else None,
        loop=None,
        broken_call=None,
        recovery_event=recovering,
        recovery_retried=bool(
            recovery.get("attempts") or any(e["attempts"] for e in request.recovery)
        ),
        cycle_exclusions=recovery.get("cycle_exclusions"),
        content_close=result.get("stop_cause") == "content_close",
        reasoning_limit=bool(request.terminal.get("reasoning_limit", {}).get("forced_closes")),
        tool_observation="unobserved",
        length_channel=None,
    )
    if turn is None:
        return row
    assistant = turn["assistant"]
    blocks = assistant["content"]
    content = "".join(b["text"] for b in blocks if b["type"] == "text")
    reasoning = "".join(b["thinking"] for b in blocks if b["type"] == "thinking")
    calls = [
        dict(name=b.get("name"), arguments=json.dumps(b.get("arguments")))
        for b in blocks
        if b["type"] == "toolCall"
    ]
    stop_cause = request.terminal.get("error", {}).get("stop_cause")
    stream_error = (
        stop_cause == "error"
        and request.meta.get("stream")
        and assistant.get("stopReason") == "error"
    )
    if stream_error:
        # Multictx's stream-error row does not score partial publication.
        row.update(
            broken_call="stream_error", tool_observation="stream_error", loop=False, leak=False
        )
    elif finish in {"stop", "length", "tool_calls"}:
        flags = text_signals(content, reasoning, finish, None)
        row["cycle"] = {
            channel: found
            for channel, text in (
                ("reasoning", reasoning),
                ("content", content),
                ("arguments", "\n".join(call["arguments"] for call in calls)),
            )
            if (found := cycle(text))
        }
        row.update(flags, leak=finish == "length" or flags["deliberation"])
        if length:
            row["length_channel"] = (
                "content" if content.strip() or calls else "reasoning" if reasoning else None
            )
        row["broken_call"] = broken_call(content, calls)
        # Pi stores parsed argument objects, not the wire JSON or held DSML logprob entries.
        row["tool_observation"] = "parsed_only"
        row["tool_schema_invalid"] = bool(
            calls and not all(tool_call_valid(call, turn["tools"]) for call in calls)
        )
        row["tool_count_mismatch"] = result.get("tool_call_count") != len(calls)
        if tokenizer and content and not row["loop"]:
            estimate = text_signals(content, reasoning, finish, tokenizer.literal_ids(content))
            row["loop_retokenized"] = estimate["loop"]
            row["uniq8_retokenized"] = round(estimate["uniq8"], 3)
    return row


class ReplayTokenizer:
    def __init__(self, source):
        from tokenizers import Tokenizer

        spec = importlib.util.spec_from_file_location(
            "incident_source_encoding", source / "encoding/encoding.py"
        )
        self.encoder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.encoder)
        self.backend = Tokenizer.from_file(str(source / "tokenizer.json"))
        data = json.loads(self.backend.to_str())
        data.update(added_tokens=[], padding=None, truncation=None)
        self.literal = Tokenizer.from_str(json.dumps(data))

    def literal_ids(self, text):
        return self.literal.encode(text, add_special_tokens=False).ids

    def prompt_ids(self, messages, thinking, preserve, effort):
        prompt = self.encoder.encode_messages(
            messages,
            "thinking" if thinking else "chat",
            drop_thinking=not preserve,
            reasoning_effort=effort if thinking else None,
        )
        return self.encoder.tokenize_prompt(prompt, SimpleNamespace(backend_tokenizer=self.backend))


def option(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def replay_input(request, turn, server, effort_mode):
    meta = request.meta
    choice = meta.get("tool_choice", "auto")
    tools = turn["tools"]
    if choice == "none":
        tools = []
    elif choice not in {"auto", "required"}:
        tools = [tool for tool in tools if tool["function"]["name"] == choice]
        if len(tools) != 1:
            return None
    messages = []
    for message in turn["messages"]:
        item = message.copy()
        if item["role"] == "developer":
            item["role"] = "system"
        if isinstance(item.get("content"), list):
            if any(part["type"] != "text" for part in item["content"]):
                return None
            item["content"] = "\n\n".join(part["text"] for part in item["content"])
        messages.append(item)
    prepend = option(server.get("argv", []), "--system-prepend")
    if prepend or tools:
        if not messages or messages[0]["role"] != "system":
            messages.insert(0, dict(role="system", content=""))
        if prepend:
            text = messages[0]["content"]
            messages[0]["content"] = prepend + ("\n\n" + text if text else "")
        if tools:
            messages[0]["tools"] = tools
    for tool in tools:
        tool["function"].setdefault("parameters", {"type": "object", "properties": {}})
        tool["function"].setdefault("strict", False)
    effort = 50
    if effort_mode == "pi":
        effort = {"high": 75, "xhigh": 75, "max": 100}.get(
            turn["assistant"].get("thinkingLevel"), 50
        )
    return dict(
        messages=messages,
        thinking=meta.get("enable_thinking", False),
        preserve=meta.get("preserve_thinking", False),
        effort=effort,
    )


@functools.cache
def fnv1a64(text):
    value = 14695981039346656037
    for byte in text.encode():
        value = (value ^ byte) * 1099511628211 & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def restore_system(request, turn, suffixes):
    """Append the extension text that Pi sent but did not save, if one suffix gives the logged hash.

    A `before_agent_start` handler can replace the system prompt of a run without recording it.
    """
    logged = ((request.meta.get("client") or {}).get("system_instruction") or {}).get("hash64")
    head = turn["messages"][0] if turn["messages"] else {}
    if logged in (None, turn["system_hash"]) or not isinstance(head.get("content"), str):
        return
    for suffix in suffixes:
        if fnv1a64(head["content"] + suffix) == logged:
            head["content"] += suffix
            turn["system_hash"] = logged
            return


def wire_body(turn, options):
    """The Chat body as the proxy forwarded it: null contents dropped, plus the fixed options."""
    messages = [
        {k: v for k, v in message.items() if k != "content" or v is not None}
        for message in turn["messages"]
    ]
    return dict(messages=messages, tools=turn["tools"], **options)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def write_ids(path, ids):
    with path.open("xb") as stream:
        stream.write(struct.pack(f"<{len(ids)}I", *ids))


def first_segment(assistant, thinking):
    kind, key = ("thinking", "thinking") if thinking else ("text", "text")
    parts = []
    for block in assistant["content"]:
        if block.get("type") != kind:
            break
        parts.append(block[key])
    return "".join(parts)


def export_replay(base, request, turn, server, tokenizer, row, args):
    if not shape_matches(request, turn):
        return "prompt_metadata_mismatch", []
    exact = False
    if args.wire_options:
        # Build the body before replay_input() adds server-side defaults to the shared tool objects.
        body = json.dumps(
            wire_body(turn, args.wire_options), ensure_ascii=False, separators=(",", ":")
        ).encode()
        exact = row["wire_bytes_match"] = len(body) == request.meta.get("body_bytes")
        (base / "request.json").write_bytes(body)
    inputs = replay_input(request, turn, server, args.effort_mode)
    if inputs is None:
        return "unsupported_prompt", []
    sampling = request.meta.get("sampling")
    write_json(
        base / "prompt.json", dict(inputs, sampling=sampling, source="pi_transcript_reconstruction")
    )
    if tokenizer is None:
        return "request_only_no_tokenizer", []
    try:
        ids = tokenizer.prompt_ids(**inputs)
    except (AssertionError, KeyError, TypeError, ValueError, NotImplementedError):
        return "template_rejected_prompt", []
    result = request.terminal.get("result", {})
    row["reconstructed_prompt_tokens"] = len(ids)
    # After retry, the terminal count may describe a different prompt. Do not certify the
    # original prompt against it, unless the request also has the logged body size.
    if (
        (row["recovery_retried"] and not exact)
        or len(ids) != result.get("prompt_tokens")
        or not ids
    ):
        write_ids(base / "candidate-prompt.u32", ids)
        return "unverified_prompt_count", []
    prompt = base / "prompt.u32"
    write_ids(prompt, ids)
    if row["recovery_event"] or row["broken_call"] == "stream_error":
        return "prompt_only_noncontiguous", []
    continuation = tokenizer.literal_ids(first_segment(turn["assistant"], inputs["thinking"]))
    if len(continuation) < 2:
        return "prompt_only_no_observed_segment", []
    combined = ids + continuation
    observed = base / "observed.u32"
    write_ids(observed, combined)
    # Leave the first continuation position out for PM6's boundary restriction.
    probes = [
        {"pos": i - 1, "target": combined[i], "label": "retokenized"}
        for i in range(max(len(ids) + 1, len(combined) - 128), len(combined))
    ]
    name = base.name
    replay = option(server.get("argv", []), "--prefill-mode", "full") == "replay"
    if replay:
        group = dict(
            name=name,
            replay=True,
            prompt=str(prompt),
            prompt_length=len(ids),
            probes=[],
            continuations=[
                dict(
                    name=f"{name}-observed", path=str(observed), length=len(combined), probes=probes
                )
            ],
        )
    else:
        # attr/seqs.py reads full-prefill probes from the combined sequence at group level.
        group = dict(
            name=name,
            replay=False,
            prompt=str(observed),
            prompt_length=len(combined),
            probes=probes,
        )
    return "approximate_attribution_panel", [group]


def private_path(root, argument):
    path = (root / argument).resolve()
    if path == root or not path.is_relative_to(root):
        raise InputError("input and output paths must stay under PI_WORKER_ROOT")
    return path


def session_files(root, arguments):
    paths = set()
    for argument in arguments:
        path = private_path(root, argument)
        if path.is_file():
            paths.add(path)
        elif path.is_dir():
            paths.update(p for p in path.rglob("*.jsonl") if p.resolve().is_relative_to(root))
        else:
            raise InputError("transcript input does not exist")
    sessions = []
    for path in sorted(paths):
        with path.open("rb") as stream:
            try:
                header = json.loads(stream.readline(65536))
            except (ValueError, UnicodeError):
                continue
        if isinstance(header, dict) and header.get("type") == "session":
            sessions.append(path)
    return sessions


def project(args, options):
    if not options["files"]:
        return
    if args.pi_packages is None:
        raise InputError("--pi-packages is required when reading sessions")
    tool = Path(__file__).with_name("incident_pi.mjs")
    # A day of hydrated turns is over a gigabyte of repeated histories, so stream them.
    with tempfile.TemporaryFile("w+") as stdin:
        json.dump(options, stdin)
        stdin.seek(0)
        with subprocess.Popen(
            ["node", str(tool), str(args.pi_packages.resolve())],
            stdin=stdin,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process:
            for line in process.stdout:
                yield json.loads(line)
        if process.returncode:
            raise InputError("Pi projection failed; check --pi-packages and Node version")


def analyze(args, root):
    capture = private_path(root, args.capture)
    for name in ("request.jsonl", "console.log"):
        private_path(root, capture / name)
    requests, servers = read_capture(capture)
    sessions = session_files(root, args.transcripts)
    submitted = [request.submitted for request in requests]
    window = args.window_ms
    opts = dict(
        files=list(enumerate(map(str, sessions))),
        lo=min(submitted, default=0) - window,
        hi=max(submitted, default=0) + window,
        responseIds=[r.response_id for r in requests if r.response_id],
        compat=dict(
            supportsMidConvoSystemMessages=args.mid_conversation_system,
            supportsDeveloperRole=args.developer_role,
            supportsStrictMode=not args.no_strict_tools,
        ),
    )
    projected = list(project(args, opts))
    turns = [t for t in projected if not t.get("invalid_session")]
    matches, status = pair(requests, turns, window)
    # Number before selecting, so a request keeps its incident name in every pass.
    numbered = list(enumerate(requests, 1))
    if args.only:
        numbered = [(i, request) for i, request in numbered if request.key[1] in args.only]
        matches = {r.key: matches[r.key] for _, r in numbered if r.key in matches}
    selected = defaultdict(list)
    for index, _ in matches.values():
        selected[str(turns[index]["file"])].append(turns[index]["entry"])
    opts["files"] = [(i, path) for i, path in opts["files"] if str(i) in selected]
    tokenizer = ReplayTokenizer(args.checkpoint) if args.checkpoint else None
    out = private_path(root, args.output)
    out.mkdir(parents=True)  # A fresh directory prevents mixing outputs from different snapshots.

    def describe(index, request, turn, reference, method):
        if turn:
            restore_system(request, turn, args.system_suffixes)
        row = observe(request, turn, tokenizer)
        reasons = [
            k
            for k in (
                "loop",
                "cycle",
                "loop_retokenized",
                "leak",
                "broken_call",
                "length_cut",
                "recovery_event",
                "tool_schema_invalid",
                "tool_count_mismatch",
                "content_close",
                "reasoning_limit",
            )
            if row.get(k)
        ]
        name = f"incident-{index:05d}"
        replay = None
        if reasons or args.only:
            if turn is None:
                replay = "no_matched_transcript"
            else:
                base = out / name
                base.mkdir()
                replay, panel = export_replay(
                    base,
                    request,
                    turn,
                    servers.get(request.key[0], {}),
                    tokenizer,
                    row,
                    args,
                )
                groups.extend(panel)
        return dict(
            row,
            name=name,
            server_instance_id=request.key[0],
            request_id=request.key[1],
            response_id=request.response_id,
            submitted_ms=request.submitted,
            pair=method,
            transcript=reference,
            terminal=request.terminal.get("event"),
            stop_cause=request.terminal.get("result", request.terminal.get("error", {})).get(
                "stop_cause"
            ),
            recovery=request.recovery,
            recovery_totals=request.terminal.get("recovery"),
            tool_grammar_events=request.grammar_events,
            incident_reasons=reasons,
            replay=replay,
        )

    rows, groups = {}, []
    owners = {}
    for index, request in numbered:
        if request.key in matches:
            turn_index, method = matches[request.key]
            descriptor = turns[turn_index]
            owners[descriptor["file"], descriptor["entry"]] = index, request, method, descriptor
        else:
            method = status.get(request.key, "unsupported_protocol")
            rows[index] = describe(index, request, None, None, method)

    def finish(index, request, turn, method, descriptor):
        reference = dict(
            path=str(sessions[descriptor["file"]].relative_to(root)), entry=descriptor["entry"]
        )
        rows[index] = describe(index, request, turn, reference, method)

    for turn in project(args, opts | {"selected": selected}) if selected else ():
        owner = owners.pop((turn.get("file"), turn.get("entry")), None)
        if owner is None:
            continue
        index, request, method, descriptor = owner
        same = "assistant" in turn and all(
            turn[k] == descriptor.get(k) for k in ("count", "system_hash", "tool_names")
        )
        finish(
            index,
            request,
            turn if same else None,
            method if same else "projection_unavailable",
            descriptor,
        )
    for index, request, _, descriptor in owners.values():
        finish(index, request, None, "projection_unavailable", descriptor)
    rows = [rows[index] for index in sorted(rows)]
    write_json(out / "panel.json", dict(groups=groups, prompt_mode="approximate-pi-transcript"))
    write_json(
        out / "report.json",
        dict(
            summary=dict(
                requests=len(rows),
                pi_sessions=len(sessions),
                pi_candidate_turns=len(turns),
                invalid_sessions=sum(bool(t.get("invalid_session")) for t in projected),
                pairing=Counter(row["pair"] for row in rows),
                incidents=sum(bool(row["incident_reasons"]) for row in rows),
                reasons=Counter(reason for row in rows for reason in row["incident_reasons"]),
                attribution_groups=len(groups),
            ),
            rows=rows,
        ),
    )


def main():
    os.umask(0o077)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, help="Capture directory under PI_WORKER_ROOT")
    parser.add_argument(
        "--transcripts", nargs="*", default=[], help="Pi v3 files/directories under PI_WORKER_ROOT"
    )
    parser.add_argument(
        "--output", required=True, help="Fresh output directory under PI_WORKER_ROOT"
    )
    parser.add_argument(
        "--pi-packages", type=Path, help="Pi install's node_modules/@earendil-works directory"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="1214 checkpoint with tokenizer.json and encoding/encoding.py",
    )
    parser.add_argument(
        "--window-ms",
        type=int,
        default=15000,
        help="Maximum start-time difference without a response ID",
    )
    parser.add_argument(
        "--system-suffixes",
        type=json.loads,
        default=[],
        help="JSON list of extension texts to try after the saved system prompt",
    )
    parser.add_argument(
        "--wire-options",
        type=json.loads,
        help="JSON object of the remaining body fields; also writes and size-checks request.json",
    )
    parser.add_argument(
        "--no-strict-tools",
        action="store_true",
        help="The collecting model's compat had supportsStrictMode false",
    )
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        help="Describe only these request IDs, and export each one even without an incident reason",
    )
    parser.add_argument("--effort-mode", choices=("default", "pi"), default="default")
    parser.add_argument("--mid-conversation-system", action="store_true")
    parser.add_argument("--developer-role", action="store_true")
    args = parser.parse_args()
    try:
        root = Path(os.environ["PI_WORKER_ROOT"]).resolve(strict=True)
        if root.name != "private" or not root.is_dir() or args.window_ms < 0:
            raise InputError("use a private PI_WORKER_ROOT and a nonnegative time window")
        analyze(args, root)
    except InputError as error:
        parser.exit(1, f"Incident analysis failed: {error}.\n")
    except (KeyError, OSError, ValueError, TypeError, ImportError, RuntimeError):
        parser.exit(
            1,
            "Incident analysis failed: check private inputs, dependencies and fresh output directory.\n",
        )


if __name__ == "__main__":
    main()
