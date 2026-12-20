"""Single-host ABBA schedule, private block receipts, and paired leak/loop scores."""

import hashlib
import http.client
import itertools
import json
import math
import os
import re
import signal
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from enum import StrEnum
from math import comb
from pathlib import Path

FIRST_SEED = 875 << 24
FINISH_LENGTH, FINISH_TOOL_CALLS = 1, 2  # leak_gate_1214.FINISH codes
DSML_ID = 128825
# Broken tool calls in the hosted full model's 4b capture (HOSTED-4B: 0 of 100).
BROKEN_REFERENCE = 0
THINK_CLOSE_ID = 128822
SPIKE = 0.10  # DIAG-C2-LEAKS: content P(think-close) above 0.10 separated outcomes perfectly.
# Judged completeness: a private Claude judgement of every row on the work list, in the
# vocabulary of the EOT A/B judgement (eot-ab-20261219-1632/completeness.json).
JUDGE_CODES = frozenset(
    (
        "COMPLETE",
        "COMPLETE_CLOSER_TRIMMED",
        "LEAK_DELIBERATION",
        "OK_TOOL_CALL",
        "OK_SHORT",
        "CUT_MID_SENTENCE",
        "CUT_MISSING_SECTION",
        "CUT_CODE_UNFINISHED",
    )
)
EOS_SAMPLE = 20  # Per arm: the first EOS-stopped rows in seed order (seeds carry no ordering).
# Self-addressed planning in a user-facing reply: third-person references to the user, plans to
# present, revise, offer or ask, and terse self-review notes, outside fenced code. Derived from the
# EOT A/B judge's post-answer scan, which found the cal1 leak outside the EOS sample. A hit selects
# an EOS-stopped row for the private judgement; it is never a leak by itself.
DELIBERATION_MARKERS = re.compile(
    r"\b[Tt]he user'?s?\b|Keep (?:it )?concise|Good catch|\bHmm\b|(?:^|\n)\s*Wait\b"
    r"|Let me (?:present|refine|finalize|fix|re-?check|double-check|reconsider|verify)"
    r"|I'll (?:just )?(?:present|ask|offer|finalize|provide)|Should I (?:ask|offer|mention)"
    r"|Provide (?:a )?(?:polished|concise|final)|\b(?:Offer|Avoid|Keep|Good|Fine)\.(?=\s|$)"
    r"|Also note:|Actually,? (?:I|let|we|the)\b"
)
FENCED_CODE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
RELEASE_RULES = ("strict", "beat-cal1")
JUDGED_LIMIT = 1  # The strict rule allows at most one judged failure.
LEAK_CAP = 6144
LOOP_CAP = 65536
MAX_CONTEXT = 262144
WIDTH = 8
# Round up 5 min startup/teardown + 12 min incident work + S37 deadlines.
BLOCK_ESTIMATES = (34 * 60, 34 * 60, 29 * 60, 29 * 60)
CAMPAIGN_ESTIMATE = sum(BLOCK_ESTIMATES)
STALL = 20 * 60
BLOCKS = (("decomp", 0), ("cal1", 0), ("cal1", 1), ("decomp", 1))
ORIGINAL_SEEDS = (2026121605, 2026121602, 2026121603)
LOOP_TRIALS = tuple(
    (fixture, original if extra is None else extra, 320 if extra is None else 115)
    for extra in (None, 2026121901, 2026121902)
    for fixture, original in enumerate(ORIGINAL_SEEDS)
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def schedule(group):
    return range(FIRST_SEED + 1 + 50 * group, FIRST_SEED + 51 + 50 * group)


def loop_indices(group):
    # Spread the original (long-deadline) trials across both matched groups.
    return range(group, len(LOOP_TRIALS), 2)


def approved_json(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "approved replay input digest mismatch")
    return json.loads(raw)


def inputs(request, request_sha, panel, panel_sha):
    try:
        leak = approved_json(request, request_sha)
        require(
            len(leak["messages"]) == 82 and len(leak["tools"]) == 9,
            "expected the approved 875 projection",
        )
        loops = approved_json(panel, panel_sha)
        require(len(loops) == len(ORIGINAL_SEEDS), "expected three S37 fixtures")
        for fixture, item in enumerate(loops):
            prompt_tokens = item["prompt_tokens"]
            require(
                type(prompt_tokens) is int
                and 0 < prompt_tokens <= MAX_CONTEXT - LOOP_CAP
                and item["fixture"] == fixture
                and item["request"].get("reasoning_effort") == "xhigh"
                and item["request"]["messages"],
                "invalid S37 fixture or max-profile context overflow",
            )
        return leak, loops
    except Exception:
        raise RuntimeError("invalid approved private replay input") from None


def body(request, seed, cap, *, alternatives):
    result = dict(
        request,
        model="deepseek",
        seed=seed,
        n=1,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=cap,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        logprobs=True,
        top_logprobs=alternatives,
    )
    result.pop("max_completion_tokens", None)
    return result


def repetition(text, complete):
    """S37 counts 20 consecutive normalized lines or 10 matching paragraphs."""

    def normalize(value):
        return " ".join(re.sub(r"\d+", "#", value).split())

    lines = text.splitlines(keepends=True)
    if lines and not complete and lines[-1][-1] not in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029":
        lines.pop()
    keys = filter(None, map(normalize, lines))
    if any(sum(1 for _ in run) >= 20 for _, run in itertools.groupby(keys)):
        return True
    paragraphs = re.split(r"\n[^\S\n]*\n", text)
    if not complete:
        paragraphs.pop()
    return any(n >= 10 for n in Counter(filter(None, map(normalize, paragraphs))).values())


class Phase3Failure(StrEnum):
    HTTP_STATUS = "replay_http_status"
    TIMEOUT = "replay_io_timeout"
    TRANSPORT = "replay_transport"
    LOOP_EVENT = "loop_malformed_event"
    LOOP_STREAM = "loop_stream_error"
    LOOP_CHOICE = "loop_choice"
    LOOP_FINISH = "loop_finish_or_usage"
    LOOP_USAGE = "loop_usage"
    LOOP_SETTLE = "loop_not_settled"
    INTERNAL = "collection_internal"


class ReplayError(RuntimeError):
    def __init__(self, kind):
        super().__init__(kind.value)
        self.kind = kind


def require_replay(condition, kind):
    if not condition:
        raise ReplayError(kind)


class TrialDeadline(Exception):
    pass


def alarm(_signal, _frame):
    raise TrialDeadline


class CompletionIds:
    """Observe published sampled IDs in SSE order without retaining text or guessing framing."""

    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.ids = []
        self.spans = []
        self.read_error = False
        self.tool_calls_wellformed = None
        self.response_id = None

    def tap(self, lines):
        """Pass SSE lines through unchanged, checking each published tool-call batch.

        Only a chunk whose delta carries `tool_calls` is a batch; the final chunk naming the
        `tool_calls` finish reason has an empty delta and is not checked. Well formed means every
        call has a name and arguments that parse as a strict JSON object (no NaN or Infinity,
        as the warmup reader requires). The strict reader still
        validates the event sequence and the batch framing.
        """
        for line in lines:
            if self.response_id is None and line.startswith(b"data:"):
                # The response ID keys the server's request_done stop cause; one per stream.
                with suppress(ValueError, AttributeError):
                    self.response_id = json.loads(line[5:]).get("id")
            if b"tool_calls" in line and line.startswith(b"data:"):
                try:
                    choices = json.loads(line[5:]).get("choices") or ()
                    batches = [
                        ch["delta"]["tool_calls"]
                        for ch in choices
                        if "tool_calls" in (ch.get("delta") or {})
                    ]
                    ok = all(
                        call["function"]["name"]
                        and isinstance(
                            json.loads(call["function"]["arguments"], parse_constant=_no_constant),
                            dict,
                        )
                        for batch in batches
                        for call in batch
                    )
                except (ValueError, KeyError, TypeError, AttributeError):
                    batches, ok = [None], False
                if batches:
                    self.tool_calls_wellformed = ok and self.tool_calls_wellformed is not False
            yield line

    def observe(self, choice):
        if self.read_error:
            return
        try:
            logprobs = choice.get("logprobs") or {}
            for code, channel in enumerate(("reasoning_content", "content")):
                tokens = logprobs.get(channel)
                if not tokens:
                    continue
                if not self.spans or self.spans[-1][1] != code:
                    self.spans.append([len(self.ids), code])
                self.ids.extend(self.vocabulary.get(bytes(token["bytes"])) for token in tokens)
        except TrialDeadline:
            raise
        except Exception:
            self.read_error = True

    def record(self, completion_tokens, *, finish, complete):
        known = sum(token is not None for token in self.ids)
        return dict(
            finish=finish,
            stop_token_id=None,  # Chat SSE does not report a stop ID, even on a normal EOT.
            stream_complete=int(complete),
            completion_tokens=completion_tokens,
            token_ids=self.ids,
            channel_spans=self.spans,
            known_ids=known,
            read_error=int(self.read_error),
            full_count_match=int(
                complete and not self.read_error and known == len(self.ids) == completion_tokens
            ),
        )


def _no_constant(name):
    raise ValueError(f"non-finite JSON constant {name}")


def deliberation_markers(content):
    """The number of distinct deliberation markers in visible content outside fenced code."""
    prose = FENCED_CODE.sub("", content)
    return len({match.group(0).strip() for match in DELIBERATION_MARKERS.finditer(prose)})


def broken_call(content_ids, finish, tool_calls_wellformed):
    """Classify a broken tool call from the reader's visible content IDs, or return None.

    The reader drops the held DSML opener of a tool_calls finish byte for byte, and rejects any
    other unexplained content bytes (a held opener at a stop or length finish fails the capture,
    which fails the block closed), so a DSML marker among the visible IDs is a leaked opener.
    - malformed_call: a tool_calls finish without a well-formed batch;
    - dsml_in_content: the DSML marker in visible content;
    - cut_mid_call: the same at a length finish.
    """
    if finish == FINISH_TOOL_CALLS and not tool_calls_wellformed:
        return "malformed_call"
    if DSML_ID in content_ids:
        return "cut_mid_call" if finish == FINISH_LENGTH else "dsml_in_content"
    return None


def precursor(row):
    """Maximum content P(think-close) over the sealed boundary alternatives of one leak row."""
    return max(
        (
            math.exp(value)
            for _, alternatives in row["content_logprobs"]
            for aid, value in alternatives
            if aid == THINK_CLOSE_ID
        ),
        default=0.0,
    )


def request_log_path(root, index):
    """The leak server's request_done log for one block (ninfer-serve --request-log-jsonl)."""
    return root / f"requests-block-{index + 1:02d}.jsonl"


# request_done finish reason -> the stop causes it admits (log schema 25, as stop_causes.py).
FINISH_CAUSES = {
    "stop_token": ("eos", "content_close", "other"),
    "stop_string": ("stop_string",),
    "output_limit": ("length",),
    "context_capacity": ("length",),
    "cancelled": ("cancelled",),
    "none": ("other",),
}


def request_records(root, index):
    """One block's request_done results by OpenAI response ID; a malformed, unsupported or
    duplicate record raises."""
    records = {}
    with request_log_path(root, index).open(encoding="utf-8") as log:
        for line in log:
            event = json.loads(line)
            if (
                event.get("artifact_type") != "ninfer_serve_request_log"
                or event.get("event") != "request_done"
            ):
                continue
            # Schema 25 (ca0ed8c4d) is the first request_done record with a stop cause.
            require(event.get("schema_version") == 25, "unsupported request log schema")
            request, result = event["request"], event["result"]
            require(request.get("protocol") == "openai_chat_completions", "unexpected protocol")
            response_id = request.get("response_id")
            require(isinstance(response_id, str) and response_id, "request_done without an ID")
            require(response_id not in records, "duplicate response ID in a request log")
            require(
                result.get("stop_cause") in FINISH_CAUSES.get(result.get("finish_reason"), ())
                and type(result.get("tool_call_count")) is int
                and result["tool_call_count"] >= 0,
                "invalid request_done result",
            )
            records[response_id] = result
    return records


def stop_causes(root, blocks):
    """Server stop cause by (arm, seed), joined one to one: every sealed leak row names a unique
    response ID with exactly one record in its own block's log, and the record's finish agrees
    with the row's wire finish. Anything else raises, so no judgement or verdict is published."""
    causes, seen = {}, set()
    for block in blocks:
        records = request_records(root, block["block"])
        for row in block["leak"]:
            response_id = row.get("response_id")
            require(response_id not in seen, "duplicate sealed response ID")
            seen.add(response_id)
            result = records.get(response_id)
            require(result is not None, "leak row without a server stop cause")
            wire = (
                FINISH_TOOL_CALLS
                if result["tool_call_count"]
                else FINISH_LENGTH
                if result["stop_cause"] == "length"
                else 0
            )
            require(row["finish"] == wire, "wire finish disagrees with the request log")
            causes[block["arm"], row["seed"]] = result["stop_cause"]
    return causes


def judged_replies(root, block):
    """Digest of each leak row's reply record (token IDs and channel spans) in the block's
    completion-ids sidecar, which the judge decodes and reads. The sidecar must exist and belong
    to this sealed block; the file is read once and the digests come from that buffer."""
    path = completion_ids_path(root, block["block"])
    require(path.is_file(), "judged reply sidecar missing")
    sidecar = json.loads(path.read_bytes())
    require(
        (sidecar.get("block"), sidecar.get("arm"), sidecar.get("binding_sha256"))
        == (block["block"], block["arm"], block["binding_sha256"]),
        "judged reply sidecar is for another block",
    )
    replies = {
        record["seed"]: hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        for record in sidecar["leak"]
    }
    require(
        len(replies) == len(sidecar["leak"]) == len(block["leak"])
        and replies.keys() == {row["seed"] for row in block["leak"]},
        "judged reply sidecar does not cover the block",
    )
    return replies


def judge_worklist(root, blocks):
    """Rows a private judge must read, per arm in seed order:
    - every terminator (content-close) stop, every precursor spike and every length finish;
    - every remaining EOS stop with a deliberation marker;
    - the first EOS_SAMPLE EOS stops in seed order among those not selected by the first rule
      (spiked and terminator rows are excluded, marked rows are not).
    Each item carries the digest of the reply the judge reads (the row's record in the block's
    completion-ids sidecar), so a missing, swapped or replaced reply invalidates its code. Every
    leak row must join its server stop cause one to one and carry its marker count."""
    causes = stop_causes(root, blocks)
    items, eos = {}, {"decomp": [], "cal1": []}
    captures = {}
    for block in blocks:
        replies = judged_replies(root, block)
        for row in block["leak"]:
            cause = causes[block["arm"], row["seed"]]
            sets = (
                ["terminator"] * (cause == "content_close")
                + ["precursor"] * (precursor(row) > SPIKE)
                + ["length"] * (row["finish"] == FINISH_LENGTH)
            )
            require(type(row.get("markers")) is int, "leak row without a marker count")
            if not sets and cause == "eos" and row["finish"] == 0:  # Tool batches end on EOS.
                eos[block["arm"]].append(row["seed"])
                sets = ["marker"] * (row["markers"] > 0)
            if sets:
                items[block["arm"], row["seed"]] = sets
            captures[block["arm"], row["seed"]] = replies[row["seed"]]
    for arm, seeds in eos.items():
        for seed in sorted(seeds)[:EOS_SAMPLE]:
            items[arm, seed] = [*items.get((arm, seed), ()), "eos_sample"]
    return [
        dict(arm=arm, seed=seed, sets=sets, capture_sha256=captures[arm, seed])
        for (arm, seed), sets in sorted(items.items())
    ]


class IncompleteJudgement(RuntimeError):
    """The judgement, its replies or its stop causes do not cover the current work list."""


def read_judgement(root, blocks):
    """(codes by (arm, seed), attestation), or (None, None) while root/judged.json is absent.

    The file must hold the work list's sha256 and exactly one known code for each work-list row,
    each naming the capture_sha256 of the reply it judged; the replies are re-hashed and the stop
    causes re-joined here, at verdict time. The attestation names the work list's and the judged
    file's sha256, both from the buffers validated here. Any coverage failure (a missing sidecar
    or stop cause, a partial, stale or unbound judgement) raises IncompleteJudgement."""
    path = root / "judged.json"
    if not path.exists():
        return None, None
    try:
        worklist = judge_worklist(root, blocks)
        digest = hashlib.sha256(json.dumps(worklist, sort_keys=True).encode()).hexdigest()
        raw = path.read_bytes()
        judged = json.loads(raw)
        require(judged.get("worklist_sha256") == digest, "judgement is for another work list")
        codes = {(row["arm"], row["seed"]): row["code"] for row in judged["rows"]}
        require(len(codes) == len(judged["rows"]), "duplicate judged rows")
        require(codes.keys() == {(i["arm"], i["seed"]) for i in worklist}, "judgement coverage")
        replies = {(i["arm"], i["seed"]): i["capture_sha256"] for i in worklist}
        require(
            all(
                row.get("capture_sha256") == replies[row["arm"], row["seed"]]
                for row in judged["rows"]
            ),
            "judged code for another reply",
        )
        require(set(codes.values()) <= JUDGE_CODES, "unknown judged code")
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise IncompleteJudgement(f"{type(error).__name__}: {error}") from error
    return codes, dict(worklist_sha256=digest, judged_sha256=hashlib.sha256(raw).hexdigest())


def judged_failure(code):
    return code == "LEAK_DELIBERATION" or code.startswith("CUT_")


def loop_sample(port, request, prompt_tokens, seconds, *, ids=None):
    """Retain partial evidence at the S37 deadline, never the streamed text."""
    from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture

    channels = {channel: [] for channel in capture.CHANNELS}
    stream = capture.ChatStream()
    connection = http.client.HTTPConnection("127.0.0.1", port)
    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(request),
            {"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            require_replay(response.status == 200, Phase3Failure.HTTP_STATUS)
            for choice in stream.read(response):
                if ids is not None:
                    ids.observe(choice)
                for channel, text in choice["delta"].items():
                    channels[channel].append(text)
    except TrialDeadline:
        pass
    except capture.CaptureError as error:
        kind = {
            capture.CaptureFailure.STREAM_ERROR: Phase3Failure.LOOP_STREAM,
            capture.CaptureFailure.CHOICE: Phase3Failure.LOOP_CHOICE,
            capture.CaptureFailure.FINISH_OR_USAGE: Phase3Failure.LOOP_FINISH,
            capture.CaptureFailure.TERMINATOR: Phase3Failure.LOOP_FINISH,
            capture.CaptureFailure.DUPLICATE_USAGE: Phase3Failure.LOOP_USAGE,
        }.get(error.kind, Phase3Failure.LOOP_EVENT)
        raise ReplayError(kind) from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        connection.close()
    finish, usage = stream.finish_usage or (None, None)
    complete = stream.complete
    completion_tokens = None
    if usage is not None:
        completion_tokens = usage.get("completion_tokens")
        observed = usage.get("prompt_tokens")
        require_replay(
            type(observed) is int
            and observed == prompt_tokens
            and type(completion_tokens) is int
            and 0 <= completion_tokens <= LOOP_CAP,
            Phase3Failure.LOOP_USAGE,
        )
    repeated = any(repetition("".join(parts), complete) for parts in channels.values())
    cap_hit = finish == "length" and completion_tokens == LOOP_CAP
    row = dict(
        repeated=int(repeated),
        cap_hit=int(cap_hit),
        deadline=int(not complete),
        outcome=1 if repeated or cap_hit else (0 if complete else None),
        completion_tokens=completion_tokens,
    )
    if ids is not None:
        row["capture"] = ids.record(
            completion_tokens, finish=capture.FINISH.get(finish), complete=complete
        )
    return row


def collect(index, port, request, loops, capture, vocabulary, progress, settle):
    _, group = BLOCKS[index]
    token_bytes = {token: raw for raw, token in vocabulary.items()}

    def incident(seed, *, warmup=False):
        ids = CompletionIds(vocabulary)
        deadline = time.monotonic() + 3 * BLOCK_ESTIMATES[index]
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(body(request, seed, LEAK_CAP, alternatives=20)),
                {"Content-Type": "application/json"},
            )
            with connection.getresponse() as response:
                require_replay(response.status == 200, Phase3Failure.HTTP_STATUS)
                row = capture.receive_sse(
                    ids.tap(response),
                    vocabulary,
                    prompt_tokens=capture.PROMPT_TOKENS,
                    deadline=deadline,
                    warmup=warmup,
                    observe=ids.observe,
                )
        finally:
            connection.close()
        broken = broken_call(row["content_ids"], row["finish"], ids.tool_calls_wellformed)
        content = b"".join(token_bytes[token] for token in row["content_ids"])
        markers = deliberation_markers(content.decode("utf-8", "replace"))
        sealed = dict(
            row, seed=seed, broken_call=broken, response_id=ids.response_id, markers=markers
        )
        return sealed, dict(
            ids.record(row["completion_tokens"], finish=row["finish"], complete=True), seed=seed
        )

    _, warmup_ids = incident(FIRST_SEED + 101 * group, warmup=True)
    progress()
    seeds = list(schedule(group))
    rows, incident_ids = [], []
    with ThreadPoolExecutor(max_workers=WIDTH) as pool:
        for start in range(0, len(seeds), WIDTH):
            futures = [pool.submit(incident, seed) for seed in seeds[start : start + WIDTH]]
            for future in as_completed(futures):
                row, ids = future.result()
                del row["content_ids"], row["reasoning_ids"]
                rows.append(row)
                incident_ids.append(ids)
                progress()
    loop_rows, loop_ids = [], []
    for i in loop_indices(group):
        fixture, seed, seconds = LOOP_TRIALS[i]
        item = loops[fixture]
        row = loop_sample(
            port,
            body(item["request"], seed, LOOP_CAP, alternatives=0),
            item["prompt_tokens"],
            seconds,
            ids=CompletionIds(vocabulary),
        )
        settle()
        loop_ids.append(dict(row.pop("capture"), trial=i, seed=seed))
        loop_rows.append(dict(row, trial=i, seed=seed))
        progress()
    return (
        sorted(rows, key=lambda row: row["seed"]),
        loop_rows,
        dict(
            warmup=warmup_ids, leak=sorted(incident_ids, key=lambda row: row["seed"]), loop=loop_ids
        ),
    )


def write_seal(path, data):
    """Replace a receipt atomically, then flush its directory entry.

    The name is visible before the directory flush succeeds. Admission verdicts must
    use this for a private record and publish the public link only after it returns.
    """
    replace_seal(path, data)
    sync_directory(path.parent)


def replace_seal(path, data):
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, path)
    except BaseException:
        if staged is not None:
            staged.unlink(missing_ok=True)
        raise


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def completion_ids_path(root, index):
    return root / f"block-{index + 1:02d}-completion-ids.json"


def save_completion_ids(root, index, binding_sha256, captures):
    """Save a private diagnostic only after the corresponding mandatory block seal."""
    path = completion_ids_path(root, index)
    with suppress(OSError, ValueError):
        replace_seal(
            path, dict(block=index, binding_sha256=binding_sha256, arm=BLOCKS[index][0], **captures)
        )
        try:
            sync_directory(root)
        except OSError:
            path.unlink(missing_ok=True)


def completion_ids_digest(root, index):
    with suppress(OSError), completion_ids_path(root, index).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
    return None


def seal_path(root, index):
    return root / f"block-{index + 1:02d}.json"


def placements_match(settings):
    """Within an arm, the same usable per-card budgets must produce the same map."""
    by_budget = {}
    for row in settings:
        budget = tuple(row["usable_bytes"])
        placement = row["placement"]
        if by_budget.setdefault(budget, placement) != placement:
            return False
    return True


def read_prefix(root, binding_sha256):
    prefix = []
    for index, (arm, group) in enumerate(BLOCKS):
        path = seal_path(root, index)
        if not path.exists():
            continue
        row = json.loads(path.read_bytes())
        require(
            index == len(prefix)
            and row["block"] == index
            and row["arm"] == arm
            and row.get("binding_sha256") == binding_sha256
            and [x["seed"] for x in row["leak"]] == list(schedule(group))
            and [(x["trial"], x["seed"]) for x in row["loop"]]
            == [(i, LOOP_TRIALS[i][1]) for i in loop_indices(group)],
            "invalid sealed ABBA block or missing predecessor",
        )
        prefix.append(row)
    for arm in ("decomp", "cal1"):
        require(
            placements_match(row["settings"] for row in prefix if row["arm"] == arm),
            "placement changed at equal usable budgets within an arm",
        )
    return prefix


def paired(candidate, control):
    require(candidate.keys() == control.keys(), "unmatched replay requests")
    counts = Counter((candidate[k], control[k]) for k in candidate)
    a, b = counts[1, 0], counts[0, 1]
    n = a + b
    observed = n + counts[1, 1] + counts[0, 0]
    return dict(
        common_observed=observed,
        paired_risk_difference=(a - b) / observed if observed else None,
        candidate_missing_only=counts[None, 0] + counts[None, 1],
        cal1_missing_only=counts[0, None] + counts[1, None],
        both_missing=counts[None, None],
        both_flagged=counts[1, 1],
        neither=counts[0, 0],
        candidate_only=a,
        cal1_only=b,
        candidate_censored=sum(x is None for x in candidate.values()),
        cal1_censored=sum(x is None for x in control.values()),
        censored_pairs=sum(count for pair, count in counts.items() if None in pair),
        mcnemar_exact_p=min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2**n),
    )


def report(blocks, judgement=None, *, release_rule="strict"):
    """The 4b decision. `judgement` is read_judgement's result, which exists only with complete
    stop-cause and judgement coverage. Without it the status is `awaiting_judgement`, never a
    terminal `pass`, `fail` or `inconclusive`."""
    require(len(blocks) == len(BLOCKS), "incomplete ABBA comparison")
    require(release_rule in RELEASE_RULES, "unknown release rule")

    def outcomes(arm, panel, key, score):
        return {
            row[key]: score(row) for block in blocks if block["arm"] == arm for row in block[panel]
        }

    candidate, cal1 = (
        outcomes(arm, "leak", "seed", lambda r: r["failure"]) for arm in ("decomp", "cal1")
    )
    tools = [
        sum(outcomes(arm, "leak", "seed", lambda r: r["finish"] == 2).values())
        for arm in ("decomp", "cal1")
    ]
    # Both rules check broken calls against the hosted full model's rate. Only beat-cal1
    # also compares the tool-call rate to cal1 on the 100 paired seeds.
    broken = [
        Counter(
            row["broken_call"]
            for block in blocks
            if block["arm"] == arm
            for row in block["leak"]
            if row["broken_call"] is not None
        )
        for arm in ("decomp", "cal1")
    ]
    spikes = [
        sum(
            precursor(row) > SPIKE
            for block in blocks
            if block["arm"] == arm
            for row in block["leak"]
        )
        for arm in ("decomp", "cal1")
    ]
    # Judged failures: a length finish, or a judged deliberation leak or premature cut. The
    # automated `failure` flag misses most terminator-hidden leaks, so it is reported only.
    judged = None
    if judgement is not None:
        judged = [
            sum(
                row["finish"] == FINISH_LENGTH
                or judged_failure(judgement.get((arm, row["seed"]), ""))
                for block in blocks
                if block["arm"] == arm
                for row in block["leak"]
            )
            for arm in ("decomp", "cal1")
        ]
    loop_a, loop_b = (
        outcomes(arm, "loop", "trial", lambda r: r["outcome"]) for arm in ("decomp", "cal1")
    )
    bounds = [
        sum(
            (fill if x is None else x) - (1 - fill if y is None else y)
            for x, y in zip(loop_a.values(), (loop_b[key] for key in loop_a), strict=True)
        )
        / len(loop_a)
        for fill in (0, 1)
    ]
    checks = dict(spikes=spikes[0] <= 1, broken_calls=sum(broken[0].values()) <= BROKEN_REFERENCE)
    improved = False
    if judged is None:
        status = "awaiting_judgement"
    elif release_rule == "beat-cal1":
        # Use the upper bound so a censored trial cannot establish non-regression by itself.
        checks.update(
            judged_leaks=judged[0] <= judged[1],
            tool_calls=tools[0] >= tools[1] - 5,
            loops=bounds[1] <= 0,
        )
        status = "pass" if all(checks.values()) else "fail"
        improved = judged[0] < judged[1] or tools[0] > tools[1] or bounds[1] < 0
    else:
        checks["judged_leaks"] = judged[0] <= JUDGED_LIMIT
        if not checks["spikes"] or not checks["broken_calls"]:
            status = "fail"
        elif judged[1] < 3:
            status = "inconclusive"
        else:
            status = "pass" if checks["judged_leaks"] else "fail"
            improved = status == "pass"  # At most one failure vs at least three in cal1.
    return dict(
        status=status,
        release_rule=release_rule,
        checks=checks,
        improved_over_cal1=improved,
        interpretation="single-host incident screen; not an inferential release claim",
        mcnemar_assumption="conditional on independent exchangeable discordance signs",
        visits=[
            {
                key: block[key]
                for key in ("block", "arm", "attempt", "started_unix_ns", "ended_unix_ns")
            }
            | block["settings"]
            for block in blocks
        ],
        leak=dict(
            pairs=len(candidate),
            decomp_failed=sum(candidate.values()),
            cal1_failed=sum(cal1.values()),
            decomp_spikes=spikes[0],
            cal1_spikes=spikes[1],
            decomp_judged_failures=None if judged is None else judged[0],
            cal1_judged_failures=None if judged is None else judged[1],
            judged_codes=None if judgement is None else dict(Counter(judgement.values())),
            decomp_tools=tools[0],
            cal1_tools=tools[1],
            decomp_broken_calls=dict(broken[0]),
            cal1_broken_calls=dict(broken[1]),
            broken_reference=BROKEN_REFERENCE,
            **paired(candidate, cal1),
            by_group=[
                dict(
                    group=group,
                    **paired(
                        {seed: candidate[seed] for seed in schedule(group)},
                        {seed: cal1[seed] for seed in schedule(group)},
                    ),
                )
                for group in (0, 1)
            ],
        ),
        loop=dict(
            trials=len(loop_a),
            decomp_flagged=sum(x == 1 for x in loop_a.values()),
            cal1_flagged=sum(x == 1 for x in loop_b.values()),
            historical_cal1_flagged=0,
            historical_1017_flagged=2,
            historical_trials=9,
            scheduled_risk_difference_bounds=bounds,
            **paired(loop_a, loop_b),
        ),
    )
