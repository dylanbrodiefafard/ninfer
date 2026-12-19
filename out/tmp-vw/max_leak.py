"""Single-host ABBA schedule, private block receipts, and paired leak/loop scores."""

import hashlib
import http.client
import itertools
import json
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
LEAK_CAP = 6144
LOOP_CAP = 65536
MAX_CONTEXT = 262144
WIDTH = 8
# Round up 5 min startup/teardown + 12 min incident work + S37 deadlines.
BLOCK_ESTIMATES = (34 * 60, 34 * 60, 29 * 60, 29 * 60)
CAMPAIGN_ESTIMATE = sum(BLOCK_ESTIMATES)
STALL = 20 * 60
BLOCKS = (("decomp", 0), ("cal1", 0), ("cal1", 1), ("decomp", 1))
FINISH_CODES = {"stop": 0, "length": 1, "tool_calls": 2}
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
        self.finish = None
        self.read_error = False

    def event(self, event):
        try:
            for choice in event["choices"]:
                if (finish := choice.get("finish_reason")) is not None:
                    self.finish = FINISH_CODES[finish]
                if self.read_error:
                    continue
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

    def lines(self, response):
        # Keep the existing incident parser and its verdict inputs independent of this observer.
        for line in response:
            if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                try:
                    self.event(json.loads(line[5:]))
                except TrialDeadline:
                    raise
                except Exception:
                    self.read_error = True
            yield line

    def record(self, completion_tokens, *, complete):
        known = sum(token is not None for token in self.ids)
        return dict(
            finish=self.finish,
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


def loop_sample(port, request, prompt_tokens, seconds, *, ids=None):
    """Retain partial evidence at the S37 deadline, never the streamed text."""
    channels = {"content": [], "reasoning_content": []}
    finish = usage = None
    complete = False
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
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    complete = True
                    break
                event = json.loads(line[5:])
                require_replay("error" not in event, Phase3Failure.LOOP_STREAM)
                if ids is not None:
                    ids.event(event)
                if event.get("usage") is not None:
                    require_replay(usage is None, Phase3Failure.LOOP_USAGE)
                    usage = event["usage"]
                for choice in event["choices"]:
                    require_replay(
                        choice["index"] == 0 and finish is None, Phase3Failure.LOOP_CHOICE
                    )
                    for channel, parts in channels.items():
                        text = choice["delta"].get(channel)
                        require_replay(
                            text is None or isinstance(text, str), Phase3Failure.LOOP_EVENT
                        )
                        if text:
                            parts.append(text)
                    finish = choice.get("finish_reason")
                    require_replay(
                        finish is None or isinstance(finish, str), Phase3Failure.LOOP_EVENT
                    )
            require_replay(complete, Phase3Failure.LOOP_FINISH)
    except TrialDeadline:
        pass
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ReplayError(Phase3Failure.LOOP_EVENT) from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        connection.close()
    require_replay(
        not complete or (finish in FINISH_CODES and usage is not None), Phase3Failure.LOOP_FINISH
    )
    completion_tokens = None
    if usage is not None:
        require_replay(isinstance(usage, dict), Phase3Failure.LOOP_USAGE)
        completion_tokens = usage.get("completion_tokens")
        require_replay(
            usage.get("prompt_tokens") == prompt_tokens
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
        row["capture"] = ids.record(completion_tokens, complete=complete)
    return row


def collect(index, port, request, loops, capture, vocabulary, progress, settle):
    _, group = BLOCKS[index]

    def incident(seed):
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
                    ids.lines(response),
                    vocabulary,
                    prompt_tokens=capture.PROMPT_TOKENS,
                    deadline=deadline,
                )
        finally:
            connection.close()
        return dict(row, seed=seed), dict(
            ids.record(row["completion_tokens"], complete=True), seed=seed
        )

    # Successful parsing qualifies the warmup even when the supported finish emits no text.
    _, warmup_ids = incident(FIRST_SEED + 101 * group)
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


def report(blocks):
    require(len(blocks) == len(BLOCKS), "incomplete ABBA comparison")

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
    status = (
        "inconclusive"
        if sum(cal1.values()) < 3
        else ("pass" if sum(candidate.values()) <= 1 and tools[0] >= tools[1] - 5 else "fail")
    )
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
    return dict(
        status=status,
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
            decomp_tools=tools[0],
            cal1_tools=tools[1],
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
