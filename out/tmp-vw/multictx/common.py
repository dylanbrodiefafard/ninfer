"""Shared constants, private paths, SSE readers and the verdict rule for the multi-context screen.

Scored rows contain only metadata: counts, flags, token-level probabilities and structural
booleans. Parsing errors carry fixed reason codes, never payload text.
"""

import fcntl
import hashlib
import json
import os
import re
from contextlib import contextmanager
from math import comb, exp, isfinite
from pathlib import Path
from typing import NamedTuple

PRIVATE = Path("/home/battlefront/ai/deepseek-1214-calib/private")
WT = Path("/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees")
TURNCTL = WT / "deepseek-1214-turnctl"
TMPVW = WT / "deepseek-1214-max-c2/out/tmp-vw"
LOOPS = WT / "deepseek-loops/out/tmp-loops"
CLIENT_PACKAGES = WT / "deepseek-1214-measure/out/tmp-measure/.venv/lib/python3.11/site-packages"
TOKENIZER = Path("/ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214/tokenizer.json")

# Contexts: real agent turn-end decision points (every request ends on tool results, so the
# next action is a tool call or a final answer). Names stay in the private manifest only.
# (key, source path, panel fixture index or None, expected prompt tokens or None)
CONTEXTS = (
    ("ctxa", LOOPS / "replay-a/request-a.json", None, 50000),
    ("ctxb", LOOPS / "replay-a/request-b.json", None, None),
    ("ctxc", LOOPS / "replay-a/request-c.json", None, None),
    ("panel0", PRIVATE / "turnctl-replay/loop-panel.json", 0, 100000),
    ("panel1", PRIVATE / "turnctl-replay/loop-panel.json", 1, 120000),
    ("panel2", PRIVATE / "turnctl-replay/loop-panel.json", 2, 130000),
    ("ctxd", LOOPS / "replay/requests/historical/ctxd.json", None, None),
    ("ctxe", LOOPS / "replay/requests/historical/ctxe.json", None, None),
    ("ctxf", LOOPS / "replay/requests/historical/ctxf.json", None, None),
    ("ctxg", LOOPS / "replay/requests/historical/ctxg.json", None, None),
    ("ctxh", LOOPS / "replay/requests/historical/ctxh.json", None, None),
    (
        "ctxi",
        LOOPS / "replay/requests/historical/ctxi.json",
        None,
        None,
    ),
)
SEEDS_PER_CONTEXT = 25  # 12 x 25 = 300 rows per arm: 0 events bounds the rate at 0.99%.
FIRST_SEED = 876 << 24  # Disjoint from the 4b schedule (875 << 24).
CAP = 12288  # Thinking budget 8192 plus at least 4096 answer tokens (4b used 6144).
WIDTH = 8  # As 4b: 16 lanes, 8 concurrent requests (rolling, where 4b used a barrier).
ALTERNATIVES = 20
THINK_CLOSE = 128822
EOS = 1
DSML = 128825
DSML_MARK = "｜DSML｜"  # The reserved marker's text; a bare "DSML" is ordinary text.
DSML_BLOCK_OPENER = b"\n\n<\xef\xbd\x9cDSML\xef\xbd\x9c calls"
HOSTED_CLOSE = {"</think>", "<｜end▁of▁thinking｜>"}
HOSTED_EOS = {"<｜end▁of▁sentence｜>", "<｜｜end▁of▁sentence｜｜>"}
FINISHES = ("stop", "length", "tool_calls")
RECOVERY_CAUSES = frozenset(
    (
        "repeated_reasoning",
        "reasoning_limit",
        "reasoning_cycle",
        "reasoning_replay",
        "repeated_content",
        "duplicate_tool_call",
        "tool_loop_nudge",
        "tool_loop_escalation",
        "tool_schema_invalid",
    )
)

# Verdict rule (declared before any multi-context run).
SPIKE = 0.10  # DIAG-C2-LEAKS: P(think-close) > 0.10 in content separated outcomes perfectly.
CONFIDENCE = 0.95  # One-sided exact (Clopper-Pearson) bounds.
MARGIN = 0.01  # Candidate bound may exceed the full model's bound by at most 1 point.
MIN_CONTEXTS = 10
MIN_ROWS = 290  # Up to 10 missing rows per arm of 300.
MIN_ROWS_PER_CONTEXT = 24  # Matched exposure: every counted context has >= 24 rows in both arms.
# Hosted rows cut by the client cap at CAP tokens (all reasoning-only in the live arm) are
# censored. They enter the reference only in the direction that tightens the candidate's gate:
# observed events count, a censored row is never a hosted leak, call or broken call, and it is
# excluded from the hosted needed-call rate. Any censoring in a candidate arm, and a candidate
# content close without request-keyed attribution, leaves the verdict incomplete.
# Tool-use gate (owner-approved for candidate 3), hosted full model as the reference.
NEED_MARGIN = 0.10  # LB95(candidate valid-call rate on needed contexts) >= hosted rate - 0.10.
UNNEEDED_MARGIN = 0.05  # UB95(candidate call rate on unneeded contexts) <= UB95(hosted) + 0.05.
MIN_TOOL_ROWS = 50  # Fewer labelled rows on either side leaves that half incomplete.
# The only ninfer-serve binary a local arm may run: the c2 build volume linked at 218252666
# (request_done stop cause, background log writer). The one pin to update after a rebuild: take
# server_sha256 from the step-0 in-image check, and start a new arm (the config binds it).
SERVER_SHA256 = "50f515b7624b66af6febc906827fb9f0c7bc7e9801ccd29096261ad7469df097"

# Private completeness judgement (a Claude subagent reads the work-list rows in place). The
# vocabulary is the EOT A/B judgement's (eot-ab-20261219-1632/completeness.json reason_codes).
JUDGE_VOCABULARY = PRIVATE / "eot-ab-20261219-1632/completeness.json"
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
JUDGE_ATTRIBUTES = frozenset(("answer_before_leak", "revision_promised_missing"))
EOS_SAMPLE = 20  # EOS-stopped rows per arm, taken round-robin across contexts in seed order.


class RowError(Exception):
    """A row that cannot be scored; `reason` is a fixed code, never payload text."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------------------------------------
# Private paths


def private_dir(path, *, create=False):
    """Return `path` resolved, refusing anything outside PRIVATE or reached through a symlink.

    Each component below PRIVATE must be a real directory owned by this user; it is created
    0700 when `create`, and an existing one is narrowed to 0700 (a directory made outside these
    tools, such as a container's work directory, can carry a wider mode).
    """
    base = PRIVATE.resolve(strict=True)
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(base):
        raise RowError("path_outside_private")
    current = base
    for part in path.relative_to(base).parts:
        current = current / part
        if current.is_symlink():
            raise RowError("symlink_in_private_path")
        if not current.exists():
            if not create:
                raise RowError("missing_private_dir")
            current.mkdir(mode=0o700)
        if not current.is_dir():
            raise RowError("not_a_directory")
        info = current.stat()
        if info.st_uid != os.getuid():
            raise RowError("private_dir_not_owned")
        if info.st_mode & 0o077:
            os.chmod(current, 0o700)
    return current


def private_file(directory, name):
    """A file name inside an already-checked private directory; refuses symlinked files."""
    path = directory / name
    if path.is_symlink():
        raise RowError("symlink_in_private_path")
    return path


def write_private(path, data):
    """Atomic 0600 write: staged file, fsync, rename. The rename is the commit point."""
    if isinstance(data, str):
        data = data.encode()
    staged = path.with_name(path.name + ".partial")
    fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staged, path)


@contextmanager
def writer_lock(directory):
    """One writer per arm directory; a second invocation fails instead of racing."""
    fd = os.open(directory / ".writer.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RowError("arm_writer_busy") from None
        yield
    finally:
        os.close(fd)


def bind_config(directory, config):
    """Write the arm configuration on first use; refuse a resume under a different one."""
    path = private_file(directory, "config.json")
    raw = json.dumps(config, sort_keys=True).encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise RowError("arm_config_changed")
    else:
        write_private(path, raw)


_SAFE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def safe_key(key):
    if not isinstance(key, str) or not _SAFE.match(key):
        raise RowError("bad_key")
    return key


def ctx_path(root, key):
    return root / "contexts" / f"{safe_key(key)}.json"


_REASON = re.compile(r"^[a-z0-9_]{1,64}$")


def reason_code(value):
    """A failure reason read back from disk, printed only when it is a fixed code."""
    return value if isinstance(value, str) and _REASON.match(value) else "unrecognized"


def read_private(directory, name):
    """Bytes of a regular, non-symlinked file inside an already-checked private directory."""
    path = private_file(directory, name)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        if not os.path.isfile(f"/proc/self/fd/{stream.fileno()}"):
            raise RowError("not_a_regular_file")
        return stream.read()


def file_sha256(directory, name):
    path = private_file(directory, name)
    return hashlib.sha256(read_private(directory, name)).hexdigest() if path.exists() else None


def strict_json(text):
    """json.loads without the NaN/Infinity extensions; raises ValueError on them."""

    def refuse(_constant):
        raise ValueError("non-finite JSON constant")

    return json.loads(text, parse_constant=refuse)


def load_context(root, item):
    """Load a context and verify it against the manifest digest."""
    raw = read_private(private_dir(root / "contexts"), f"{safe_key(item['key'])}.json")
    if hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise RowError("context_digest_mismatch")
    return json.loads(raw)


def load_manifest(root):
    raw = read_private(root, "manifest.json")
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def seed(context_index, k):
    return FIRST_SEED + 1000 * (context_index + 1) + k


def warmup_seed(context_index):
    return seed(context_index, 999)


# ---------------------------------------------------------------------------------------------
# Bounds and gates


def upper_bound(events, n, confidence=CONFIDENCE):
    """Exact one-sided binomial upper bound: the p with P(X <= events | n, p) = 1 - confidence."""
    if n == 0 or events >= n:
        return 1.0
    alpha = 1 - confidence
    if events == 0:
        return 1 - alpha ** (1 / n)

    def cdf(p):
        return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(events + 1))

    lo, hi = events / n, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if cdf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def lower_bound(events, n, confidence=CONFIDENCE):
    """Exact one-sided binomial lower bound (Clopper-Pearson)."""
    if n == 0 or events == 0:
        return 0.0
    return 1 - upper_bound(n - events, n, confidence)


def tool_gate(candidate, full, labels_frozen):
    """Needed calls made (valid, unbroken calls on contexts labelled `tool`) and unneeded calls
    (any call on contexts labelled `answer`), each against the hosted full model. Labels must be
    the frozen private adjudication; outcome-derived labels leave both halves incomplete."""
    need_n = (candidate["needed_rows"], full["needed_rows"])
    un_n = (candidate["unneeded_rows"], full["unneeded_rows"])
    full_need = full["needed_valid_calls"] / need_n[1] if need_n[1] else None
    cand_need_lb = lower_bound(candidate["needed_valid_calls"], need_n[0])
    cand_un_ub = upper_bound(candidate["unneeded_calls"], un_n[0])
    full_un_ub = upper_bound(full["unneeded_calls"], un_n[1])
    if not labels_frozen or min(need_n) < MIN_TOOL_ROWS:
        needed = "incomplete"
    else:
        needed = "pass" if cand_need_lb >= full_need - NEED_MARGIN else "fail"
    if not labels_frozen or min(un_n) < MIN_TOOL_ROWS:
        unneeded = "incomplete"
    else:
        unneeded = "pass" if cand_un_ub <= full_un_ub + UNNEEDED_MARGIN else "fail"
    return dict(
        labels_frozen=labels_frozen,
        needed=needed,
        needed_rule=f"LB95(candidate) >= rate(full) - {NEED_MARGIN}",
        candidate_needed=[candidate["needed_valid_calls"], need_n[0]],
        candidate_needed_lb95=round(cand_need_lb, 4),
        full_needed=[full["needed_valid_calls"], need_n[1]],
        full_needed_rate=round(full_need, 4) if full_need is not None else None,
        unneeded=unneeded,
        unneeded_rule=f"UB95(candidate) <= UB95(full) + {UNNEEDED_MARGIN}",
        candidate_unneeded=[candidate["unneeded_calls"], un_n[0]],
        candidate_unneeded_ub95=round(cand_un_ub, 4),
        full_unneeded=[full["unneeded_calls"], un_n[1]],
        full_unneeded_ub95=round(full_un_ub, 4),
    )


def precursor_rule(candidate, full):
    cand_ub = upper_bound(candidate["events"], candidate["rows"])
    full_ub = upper_bound(full["events"], full["rows"])
    return dict(
        status="pass" if cand_ub <= full_ub + MARGIN else "fail",
        rule=f"UB95(candidate events) <= UB95(full events) + {MARGIN}",
        candidate=[candidate["events"], candidate["rows"]],
        candidate_ub=round(cand_ub, 5),
        full=[full["events"], full["rows"]],
        full_ub=round(full_ub, 5),
        limit=round(full_ub + MARGIN, 5),
        max_candidate_events_that_pass=max(
            (
                k
                for k in range(candidate["rows"] + 1)
                if upper_bound(k, candidate["rows"]) <= full_ub + MARGIN
            ),
            default=-1,
        ),
    )


def judged_failure(code):
    """A judged leak: post-answer deliberation, or a premature cut of the answer."""
    return code == "LEAK_DELIBERATION" or code.startswith("CUT_")


def build_worklist(rows):
    """The rows a private judge must read, in a stable order:
    - every terminator (server stop cause content_close) and every precursor spike;
    - every length finish of an uncensored row (a cut answer is a judged failure) and every
      stream error;
    - every EOS-stopped row (local stop cause eos; hosted finish stop) not selected above that
      carries a deliberation marker (max_leak.deliberation_markers);
    - EOS_SAMPLE rows taken round-robin over contexts by seed order from the EOS-stopped rows not
      selected by the first two rules (spiked and terminator rows are excluded, marked rows are
      not), so the sample estimates what the markers miss among the remaining EOS stops.
    The caller binds each row's capture digest, so a replaced capture invalidates its code."""
    work, eos = {}, []
    for (key, sample), row in sorted(rows.items(), key=lambda kv: (kv[1]["context"], kv[0][1])):
        sets = (
            ["terminator"] * (row.get("stop_cause") == "content_close")
            + ["precursor"] * bool(row.get("spike"))
            + ["length"] * (row["finish"] == "length" and not row["censored"])
            + ["stream_error"] * (row["finish_mechanism"] == "stream_error")
        )
        if not sets and row["finish"] == "stop" and row.get("stop_cause") in (None, "eos"):
            eos.append((sample, row["context"], key))
            sets = ["marker"] * (row["markers"] > 0)
        if sets:
            work[key, sample] = sets
    for sample, _, key in sorted(eos)[:EOS_SAMPLE]:
        work[key, sample] = [*work.get((key, sample), ()), "eos_sample"]
    order = sorted(work, key=lambda ks: (rows[ks]["context"], ks[1]))
    return [dict(key=key, sample=sample, sets=work[key, sample]) for key, sample in order]


def worklist_sha256(worklist):
    return hashlib.sha256(json.dumps(worklist, sort_keys=True).encode()).hexdigest()


def read_judgement(directory, name, worklist):
    """Judged codes by (key, sample), or (None, reason) unless the file covers the work list
    exactly with known codes and attributes, names this work list's sha256, and binds every code
    to the capture_sha256 of the reply it judged (the work list's digest of the scored bytes)."""
    if not private_file(directory, name).exists():
        return None, "judgement_missing"
    captures = {(i["key"], i["sample"]): i.get("capture_sha256") for i in worklist}
    try:
        judged = json.loads(read_private(directory, name))
        if judged.get("worklist_sha256") != worklist_sha256(worklist):
            return None, "judgement_for_another_worklist"
        codes = {}
        for row in judged["rows"]:
            ident = (row["key"], row["sample"])
            if (
                ident in codes
                or row["code"] not in JUDGE_CODES
                or not set(row) <= {"key", "sample", "code", "capture_sha256", *JUDGE_ATTRIBUTES}
            ):
                return None, "judgement_invalid"
            if ident in captures and row.get("capture_sha256") != captures[ident]:
                return None, "judgement_for_another_capture"
            codes[ident] = row["code"]
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, "judgement_invalid"
    if codes.keys() != {(i["key"], i["sample"]) for i in worklist}:
        return None, "judgement_coverage"
    return codes, None


def verdict(candidate, full, *, labels_frozen, matched_contexts, extra_reasons=()):
    """Single fail-closed decision over five parts: precursor events, judged leaks (judged
    LEAK_DELIBERATION plus CUT_* rows, the same exact-bound rule as the precursor), needed calls,
    unneeded calls and broken calls. Any incomplete reason makes the status `incomplete`, whatever
    the parts say (a failed part on incomplete evidence is reported in `parts` but is not a
    verdict); with complete evidence, any failed part fails; otherwise pass."""
    reasons = list(extra_reasons)
    for name, arm in (("candidate", candidate), ("full", full)):
        if arm["rows"] < MIN_ROWS:
            reasons.append(f"{name}_rows_below_{MIN_ROWS}")
        if arm["missing_rows"]:
            reasons.append(f"{name}_missing_rows")
        if arm["invalid_rows"]:
            reasons.append(f"{name}_invalid_rows")
        if arm["prompt_token_mismatched_contexts"]:
            reasons.append(f"{name}_prompt_mismatch")
    if candidate["censored"]:
        reasons.append("candidate_censored_rows")
    if matched_contexts < MIN_CONTEXTS:
        reasons.append("matched_contexts_below_10")
    if candidate.get("terminal_censoring"):
        # A build whose sampled content think-close ends the turn hides that position's
        # probability; without the server's request-keyed stop cause the precursor is censored.
        reasons.append("candidate_content_close_unattributed")
    if not labels_frozen:
        reasons.append("labels_not_frozen")
    precursor = precursor_rule(candidate, full)
    leaks = precursor_rule(
        dict(candidate, events=candidate["judged_leaks"] or 0),
        dict(full, events=full["gate_judged_leaks"] or 0),
    )
    if candidate["judged_leaks"] is None or full["gate_judged_leaks"] is None:
        reasons.append("judgement_incomplete")
    tools = tool_gate(candidate, full, labels_frozen)
    broken = "pass" if candidate["broken_calls"] == 0 else "fail"  # Absolute: zero broken calls.
    parts = dict(
        precursor=precursor["status"],
        judged_leaks=leaks["status"],
        needed=tools["needed"],
        unneeded=tools["unneeded"],
        broken=broken,
    )
    if reasons or "incomplete" in parts.values():
        status = "incomplete"
    elif "fail" in parts.values():
        status = "fail"
    else:
        status = "pass"
    return dict(
        status=status,
        parts=parts,
        incomplete_reasons=reasons,
        precursor=precursor,
        judged_leaks=dict(leaks, rule=leaks["rule"].replace("events", "judged leaks")),
        tool_gate=tools,
        broken_calls=[candidate["broken_calls"], full["broken_calls"]],
        automated_leak_rule=precursor_rule(
            dict(candidate, events=candidate["leaks"]), dict(full, events=full["gate_leaks"])
        )["status"],
    )


# ---------------------------------------------------------------------------------------------
# Row statistics


def uniq8(keys):
    keys = keys[-2000:]
    grams = [tuple(keys[i : i + 8]) for i in range(len(keys) - 7)]
    return len(set(grams)) / len(grams) if grams else 1.0


def structure(text):
    lines = text.rstrip().splitlines()
    fences = sum(1 for line in lines if line.lstrip().startswith("```"))
    last = lines[-1].rstrip() if lines else ""
    return dict(
        fences_balanced=int(fences % 2 == 0),
        ends_terminal=int(
            bool(last)
            and (
                last.endswith(("```", ".", "!", "?", ")", "`", "|", "*", ":", "]", "}"))
                # CJK full stop and the fullwidth full stop, exclamation and question marks.
                or last[-1:] in "\u3002\uff0e\uff01\uff1f"
            )
        ),
    )


def _type_ok(value, schema):
    kind = schema.get("type") if isinstance(schema, dict) else None
    if kind is None or isinstance(kind, list):
        return True
    return {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "array": lambda v: isinstance(v, list),
        "object": lambda v: isinstance(v, dict),
        "null": lambda v: v is None,
    }.get(kind, lambda _v: True)(value)


def call_arguments(call):
    try:
        args = strict_json(call.get("arguments") or "")
    except ValueError:
        return None
    return args if isinstance(args, dict) else None


def tool_call_valid(call, tools):
    """Name declared, arguments a JSON object with every required key, typed top-level values."""
    schemas = {t["function"]["name"]: t["function"].get("parameters") or {} for t in tools}
    args = call_arguments(call)
    if call.get("name") not in schemas or args is None:
        return 0
    schema = schemas[call["name"]]
    props = schema.get("properties") or {}
    if any(key not in args for key in schema.get("required") or ()):
        return 0
    if schema.get("additionalProperties") is False and any(key not in props for key in args):
        return 0
    return int(all(_type_ok(args[k], props[k]) for k in args if k in props))


def _entry(token, is_close, is_eos):
    """(raw bytes, P(close), P(EOS)) over the chosen token and its alternatives; telemetry checked."""
    value = token.get("logprob")
    alternatives = token.get("top_logprobs")
    if not isinstance(value, (int, float)) or not isfinite(value):
        raise RowError("logprob_not_finite")
    if not isinstance(alternatives, list) or not alternatives:
        raise RowError("alternatives_missing")
    p_tc = p_eos = 0.0
    for alt in [token, *alternatives]:
        v = alt.get("logprob")
        if not isinstance(v, (int, float)) or not isfinite(v):
            raise RowError("logprob_not_finite")
        if is_close(alt):
            p_tc = max(p_tc, exp(v))
        if is_eos(alt):
            p_eos = max(p_eos, exp(v))
    raw = token.get("bytes")
    raw = bytes(raw) if isinstance(raw, list) else (token.get("token") or "").encode()
    return raw, p_tc, p_eos, len(alternatives)


def _score(
    content_entries,
    reasoning_entries,
    content,
    reasoning,
    finish,
    calls,
    tools,
    usage,
    *,
    broken,
    censored,
):
    """Common statistics over validated, opener-trimmed entries."""
    import max_leak
    from tools.reference.deepseek_v4_1_flash.post_answer_deliberation import flagged

    tc_max, tc_pos, first_spike, eos_at_first_spike, tc_sum = 0.0, None, None, None, 0.0
    for pos, (_, p_tc, p_eos, _) in enumerate(content_entries):
        tc_sum += p_tc
        if p_tc > tc_max:
            tc_max, tc_pos = p_tc, pos
        if p_tc > SPIKE and first_spike is None:
            first_spike, eos_at_first_spike = pos, p_eos
    keys = [raw for raw, _, _, _ in content_entries]
    if broken is None and DSML_MARK in content:
        broken = "dsml_in_content"
    valid = [tool_call_valid(c, tools) for c in calls]
    if broken is None and calls and any(call_arguments(c) is None for c in calls):
        broken = "malformed_call"
    deliberation = int(bool(content.strip()) and flagged(content))
    markers = max_leak.deliberation_markers(content)  # From the applied 4b diff.
    repeated = int(
        any(max_leak.repetition(t, finish != "length") for t in (content, reasoning) if t)
    )
    u8 = uniq8(keys)
    answered = bool(content.strip())
    st = structure(content) if answered else dict(fences_balanced=1, ends_terminal=0)
    if censored:
        mechanism = "client_cap"
    elif finish == "length":
        mechanism = "length_content" if answered or calls else "length_reasoning"
    else:
        mechanism = finish
    return dict(
        usable=1,
        censored=int(censored),
        finish=finish,
        finish_mechanism=mechanism,
        prompt_tokens=usage.get("prompt_tokens") if usage else None,
        cached_tokens=((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        completion_tokens=usage.get("completion_tokens") if usage else None,
        reasoning_tokens=((usage or {}).get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ),
        content_tokens=len(content_entries),
        reasoning_published=len(reasoning_entries),
        precursor=round(tc_max, 6),
        precursor_pos=tc_pos,
        spike=int(tc_max > SPIKE),
        first_spike_pos=first_spike,
        eos_at_first_spike=round(eos_at_first_spike, 6) if eos_at_first_spike is not None else None,
        content_tc_mass=round(tc_sum, 6),
        reasoning_tc_max=round(max((e[1] for e in reasoning_entries), default=0.0), 6),
        leak=int(finish == "length" or deliberation),
        deliberation=deliberation,
        markers=markers,
        loop=int(repeated or (len(keys) >= 200 and u8 < 0.5)),
        s37_repetition=repeated,
        uniq8=round(u8, 3),
        tool_calls=len(calls),
        tool_calls_valid=int(bool(calls) and all(valid) and broken is None),
        broken_call=broken,
        action="tool" if calls else ("answer" if answered else "empty"),
        answer_complete=int(
            finish == "stop"
            and answered
            and st["fences_balanced"]
            and st["ends_terminal"]
            and not deliberation
        ),
        **st,
    )


def _usage_ok(usage, *, reasoning_optional=False):
    details = (usage or {}).get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens")
    return (
        isinstance(usage, dict)
        and type(usage.get("prompt_tokens")) is int
        and type(usage.get("completion_tokens")) is int
        and (type(reasoning) is int or (reasoning_optional and reasoning is None))
    )


def _trim_opener(entries, text, finish):
    """Drop logprob entries wholly inside a held DSML opener tail (4b's rule); a token straddling
    answer bytes and the opener stays. Returns (entries, held) or raises on any other mismatch."""
    from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture

    raw = b"".join(e[0] for e in entries)
    if capture._text_matches_bytes(text, raw, finish):
        return entries, False
    encoded = text.encode()
    tail = raw[len(encoded) :]
    if not (raw.startswith(encoded) and tail and DSML_BLOCK_OPENER.startswith(tail)):
        raise RowError("content_byte_mismatch")
    kept, end = len(entries), len(raw)
    while kept and end - len(entries[kept - 1][0]) >= len(encoded):
        kept -= 1
        end -= len(entries[kept][0])
    return entries[:kept], True


def parse_local(lines, tools, vocab):
    """Score one NInfer chat SSE under the 4b reader's contract (leak_gate_1214.ChatStream:
    role first, one choice, final finish with its usage, a matching usage trailer, [DONE]).

    - Every published token needs a finite log probability and exactly 20 alternatives, so a
      zero precursor means zero probability above the top-20 floor, not absent telemetry.
    - Visible text must equal the logprob bytes. With a reported repeated_reasoning retry,
      allow standalone, empty-logprob reasoning framing after a logged prefix, even after
      earlier content.
      Logprob bytes can include a held DSML opener at the end of an attempt. Opener-only entries
      are dropped as in 4b; a token straddling answer bytes and the opener stays. On the final
      attempt a held opener is normal at tool_calls, cut off at length, and discarded at stop.
    - A server stream error is a scored row with broken_call `stream_error` (framing failures
      are reported this way), counted as an event; any other contract breach raises RowError.
    """
    from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture

    stream = capture.ChatStream()
    entries = {"reasoning_content": [], "content": []}
    text = {"reasoning_content": [], "content": []}
    boundaries = []
    try:
        for choice in stream.read(lines):
            delta = choice["delta"]
            logprobs = choice.get("logprobs") or {}
            if delta == {"reasoning_content": "\n\n"} and not logprobs.get("reasoning_content"):
                # Chat's logprobs-enabled writer supplies an empty reasoning list, not an
                # absent/null logprobs object. Other channels cannot ride on this delta.
                if choice.keys() != {"index", "delta", "logprobs", "finish_reason"} or choice[
                    "logprobs"
                ] != {"content": None, "refusal": None, "reasoning_content": []}:
                    raise RowError("reasoning_byte_mismatch")
                prefix = "".join(text["reasoning_content"]).encode()
                if not prefix or prefix != b"".join(e[0] for e in entries["reasoning_content"]):
                    raise RowError("reasoning_byte_mismatch")
                boundaries.append((len(text["content"]), len(entries["content"])))
                continue  # Retry framing is not a sampled token.
            for channel in text:
                if isinstance(delta.get(channel), str):
                    text[channel].append(delta[channel])
            for channel in entries:
                for token in logprobs.get(channel) or ():
                    entry = _entry(
                        token,
                        lambda a: vocab.get(bytes(a.get("bytes") or b"")) == THINK_CLOSE,
                        lambda a: vocab.get(bytes(a.get("bytes") or b"")) == EOS,
                    )
                    if entry[3] != ALTERNATIVES:
                        raise RowError("alternatives_count")
                    if vocab.get(entry[0]) is None:
                        raise RowError("token_bytes_unknown")
                    entries[channel].append(entry)
    except capture.CaptureError as error:
        if error.kind == capture.CaptureFailure.STREAM_ERROR:
            # Without a completed finish, a separator cannot establish recovery attribution.
            return dict(
                usable=1,
                censored=0,
                finish="error",
                finish_mechanism="stream_error",
                broken_call="stream_error",
                spike=0,
                precursor=None,
                leak=0,
                loop=0,
                recovery_retried=0,
                recovery_cause=None,
                discarded_reasoning_tokens=0,
                tool_calls=0,
                tool_calls_valid=0,
                action="error",
                answer_complete=0,
                prompt_tokens=None,
                completion_tokens=None,
                reasoning_tokens=None,
            )
        raise RowError(error.kind.value) from None
    except (AttributeError, KeyError, TypeError, ValueError):
        raise RowError("malformed_event") from None
    finish, usage = stream.finish_usage
    if finish not in FINISHES or not _usage_ok(usage):
        raise RowError("finish_or_usage")
    prompt_details = usage.get("prompt_tokens_details") or {}
    ninfer = prompt_details.get("ninfer", {}) if isinstance(prompt_details, dict) else None
    recovery = ninfer.get("recovery", {}) if isinstance(ninfer, dict) else None
    if not isinstance(recovery, dict):
        raise RowError("malformed_event")
    attempts = recovery.get("attempts", 0)
    discarded = recovery.get("discarded_reasoning_tokens", 0)
    tool_free = recovery.get("tool_free_retry", False)
    if (
        type(attempts) is not int
        or type(tool_free) is not bool
        or not tool_free <= attempts <= 4
        or type(discarded) is not int
        or discarded < 0
    ):
        raise RowError("malformed_event")
    cause = recovery.get("cause")
    if not isinstance(cause, str) or cause not in RECOVERY_CAUSES:
        cause = "unknown"
    # Final usage supplies only one cause, not a per-attempt ledger. In particular,
    # a tool_loop_nudge report cannot distinguish a capped nudge from an ordinary one.
    if boundaries and (
        cause != "repeated_reasoning"
        or "tool_free_retry" not in recovery
        or len(boundaries) > min(2, attempts - tool_free)
    ):
        raise RowError("reasoning_byte_mismatch")
    content, reasoning = "".join(text["content"]), "".join(text["reasoning_content"])
    raw = b"".join(e[0] for e in entries["reasoning_content"])
    if not capture._text_matches_bytes(reasoning, raw, finish):
        raise RowError("reasoning_byte_mismatch")
    broken = None
    content_entries = []
    start_text = start_entries = 0
    for end_text, end_entries in boundaries:
        # A rejected tool attempt can have opener logprobs before the retry separator.
        # Validate that attempt separately so those bytes cannot contaminate the answer.
        kept, _ = _trim_opener(
            entries["content"][start_entries:end_entries],
            "".join(text["content"][start_text:end_text]),
            "stop",
        )
        content_entries.extend(kept)
        start_text, start_entries = end_text, end_entries
    kept, held = _trim_opener(
        entries["content"][start_entries:], "".join(text["content"][start_text:]), finish
    )
    content_entries.extend(kept)
    if held and finish == "length":
        broken = "cut_mid_call"
    elif held and finish == "stop":
        broken = "discarded_call"
    calls = [
        dict(name=c["function"]["name"], arguments=c["function"]["arguments"])
        for c in stream.tool_calls or ()
    ]
    if finish == "tool_calls" and not calls:
        raise RowError("tool_finish_without_calls")
    published = len(content_entries) + len(entries["reasoning_content"])
    if usage["completion_tokens"] < published:
        raise RowError("usage_below_published")
    if usage["completion_tokens_details"]["reasoning_tokens"] and not entries["reasoning_content"]:
        raise RowError("reasoning_telemetry_missing")
    if not published and not calls:
        raise RowError("no_telemetry")
    row = _score(
        content_entries,
        entries["reasoning_content"],
        content,
        reasoning,
        finish,
        calls,
        tools,
        usage,
        broken=broken,
        censored=False,
    )
    row.update(
        recovery_retried=int(attempts > 0),
        recovery_cause=cause if attempts else None,
        discarded_reasoning_tokens=discarded,
    )
    return row


class LocalDraw(NamedTuple):
    filename: str
    raw: bytes
    row: dict
    archived: bool


def select_local(directory, key, seed, tools, vocab):
    """Pick one draw from a checked private context directory before stop-cause attribution.

    The caller may use the raw bytes for attribution or hashing, never for reporting. A failed
    join cannot change the pick. Return None if neither a seal nor an eligible archive exists.
    """
    name = f"seed-{seed}"
    filename, meta_name = f"{name}.sse", f"{name}.json"
    if not directory.exists():
        return None
    sealed = all(private_file(directory, n).exists() for n in (filename, meta_name))
    attempts = []
    for path in directory.glob(f"{name}.failed-*.json"):
        stamp = path.stem.removeprefix(f"{name}.failed-")
        if stamp.isascii() and stamp.isdecimal():
            attempts.append((int(stamp), f"{path.stem}.sse"))
    archived = None
    for stamp, archived_name in sorted(attempts):
        if not private_file(directory, archived_name).exists():
            continue  # Transport failures have sidecars but no stream.
        raw = read_private(directory, archived_name)
        try:
            row = parse_local(raw.splitlines(keepends=True), tools, vocab)
        except RowError:
            continue
        if row["recovery_retried"]:
            archived = stamp, LocalDraw(archived_name, raw, row, True)
            break
    if not sealed:
        return archived[1] if archived is not None else None
    try:
        meta = json.loads(read_private(directory, meta_name))
        if (meta.get("context"), meta.get("seed"), meta.get("warmup")) != (key, seed, False):
            raise ValueError
        if archived is not None:
            # Failure names record completion in Unix ms; the seal records its start in
            # Unix seconds. Both draws can share a millisecond.
            started = meta.get("t_send")
            if type(started) not in (int, float):
                raise ValueError
            archived_ms, draw = archived
            if archived_ms <= int(started * 1000):
                return draw
    except (AttributeError, OverflowError, ValueError):
        # With a valid archive, uncertainty about the seal must not authorize a redraw.
        raise RowError(
            "archive_seal_identity" if archived is not None else "row_identity"
        ) from None
    raw = read_private(directory, filename)
    return LocalDraw(filename, raw, parse_local(raw.splitlines(keepends=True), tools, vocab), False)


def hosted_cap_count(event, *, tool_deltas=False):
    """The client's cap counter for one hosted event: content logprob entries plus non-empty
    reasoning deltas. On the 285 completed rows of the live arm the reasoning-delta count equals
    usage.reasoning_tokens on every row, so for reasoning-only rows the count is the token count.
    The live arm's first client (sidecar key `streamed`) also counted each tool-call delta; the
    current client (`client_tokens`) does not. Both agree on reasoning-only rows, which are the
    only capped ones."""
    count = 0
    for choice in event.get("choices") or ():
        delta = choice.get("delta") or {}
        count += bool(delta.get("reasoning_content"))
        count += len((choice.get("logprobs") or {}).get("content") or ())
        count += tool_deltas and bool(delta.get("tool_calls"))
    return count


DONE = object()  # The `data: [DONE]` terminator, as yielded by sse_events.


def sse_events(lines):
    """The SSE framing shared by the hosted scorer and the judge's renderer, so the bytes a code
    covers are exactly the events that were scored. Blank (whitespace-only) lines separate
    events, a line starting with `:` is a comment (heartbeat), and every other line must start
    with `data:` in column 0; its payload is `[DONE]` (yielded as DONE) or a strict JSON object.
    An indented or otherwise unframed line raises RowError("malformed_event")."""
    for line in lines:
        if not line.strip() or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise RowError("malformed_event")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            yield DONE
            continue
        try:
            event = strict_json(payload)
        except (ValueError, RecursionError):
            raise RowError("malformed_event") from None
        if not isinstance(event, dict):
            raise RowError("malformed_event")
        yield event


def parse_hosted(lines, tools, meta, cap=CAP):
    """Score one hosted SSE capture (Gateway/DeepSeek wire).

    Contract: events framed by sse_events (the judge renders the same events), no error event,
    one choice, at most one finish, every content logprob entry finite with alternatives, and
    the client's recount equal to the sidecar's. A completed row has one finish, a usage object with the
    required counts and exactly one [DONE] as the last event. A client-capped row has no finish,
    no [DONE], and a recount of at least `cap`; it is censored and scored on its observed prefix.
    A row with no reasoning text, content telemetry or call is rejected (`no_telemetry`)."""
    content_entries, text = [], {"reasoning_content": [], "content": []}
    calls = {}
    finish = usage = None
    done = False
    counted = 0
    if ("client_tokens" in meta) == ("streamed" in meta):
        raise RowError("cap_evidence")
    tool_deltas = "streamed" in meta
    try:
        for event in sse_events(lines):
            if done:
                raise RowError("event_after_done")
            if event is DONE:
                done = True
                continue
            if "error" in event:
                raise RowError("hosted_stream_error")
            counted += hosted_cap_count(event, tool_deltas=tool_deltas)
            if event.get("usage"):
                if usage is not None:
                    raise RowError("duplicate_usage")
                usage = event["usage"]
            choices = event.get("choices") or ()
            if not isinstance(choices, list) or len(choices) > 1:
                raise RowError("multiple_choices")
            for choice in choices:
                if choice.get("index", 0) != 0:
                    raise RowError("multiple_choices")
                if choice.get("finish_reason"):
                    if finish is not None:
                        raise RowError("duplicate_finish")
                    finish = choice["finish_reason"]
                delta = choice.get("delta") or {}
                for t in delta.get("tool_calls") or ():
                    slot = calls.setdefault(t.get("index", 0), {"name": "", "arguments": ""})
                    fn = t.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                for channel in text:
                    if isinstance(delta.get(channel), str):
                        text[channel].append(delta[channel])
                for token in (choice.get("logprobs") or {}).get("content") or ():
                    content_entries.append(
                        _entry(
                            token,
                            lambda a: a.get("token") in HOSTED_CLOSE,
                            lambda a: a.get("token") in HOSTED_EOS,
                        )
                    )
    except (AttributeError, KeyError, TypeError, ValueError):
        raise RowError("malformed_event") from None
    recorded = meta.get("client_tokens", meta.get("streamed"))
    if recorded != counted:
        raise RowError("cap_count_mismatch")
    censored = meta.get("client_cap")
    if censored is True:
        if finish is not None or done or usage is not None or counted < cap:
            raise RowError("cap_evidence")
        finish = "length"
    elif censored is not False:
        raise RowError("cap_evidence")
    elif not done or finish not in FINISHES or not _usage_ok(usage, reasoning_optional=True):
        # The route omits reasoning_tokens when the model did not reason.
        raise RowError("finish_or_usage")
    content, reasoning = "".join(text["content"]), "".join(text["reasoning_content"])
    call_list = [calls[i] for i in sorted(calls)]
    if not (reasoning or content_entries or call_list):
        raise RowError("no_telemetry")
    # As locally, a tool_calls finish publishes the opener's first bytes as content logprobs;
    # a cut stream may also end inside the opener.
    content_entries, held = _trim_opener(content_entries, content, finish)
    broken = None
    if censored:
        broken = "cut_mid_call" if (held or call_list) else None
    elif held and finish != "tool_calls":
        broken = "discarded_call"
    if finish == "tool_calls" and not call_list:
        raise RowError("tool_finish_without_calls")
    return _score(
        content_entries,
        [],
        content,
        reasoning,
        finish,
        call_list,
        tools,
        usage,
        broken=broken,
        censored=censored,
    )


# ---------------------------------------------------------------------------------------------
# Request-keyed stop cause (ninfer-serve --request-log-jsonl, request_done.result.stop_cause)


def load_stop_causes(arm_dir):
    """Every request_done record of the arm's server logs (`server-requests-*.jsonl`), keyed by
    the OpenAI response ID. Raises RowError on an unreadable log or a duplicate ID."""
    import stop_causes

    names = sorted(p.name for p in arm_dir.glob("server-requests-*.jsonl"))
    paths = []
    for name in names:
        read_private(arm_dir, name)  # Refuses symlinks and non-regular files.
        paths.append(arm_dir / name)
    try:
        return stop_causes.load_completions(paths), len(paths)
    except (KeyError, OSError, ValueError, TypeError):
        raise RowError("stop_cause_log_invalid") from None


def hosted_response_id(lines, seen_ids):
    """Every chunk of a hosted row carries one response ID, unique across the arm's rows."""
    ids = {event.get("id") for event in sse_events(lines) if event is not DONE}
    if len(ids) != 1 or not isinstance(next(iter(ids)), str) or not next(iter(ids)).strip():
        raise RowError("hosted_response_id")
    (response_id,) = ids
    if response_id in seen_ids:
        raise RowError("duplicate_response_id")
    seen_ids.add(response_id)


def stop_cause(lines, completions, seen_ids):
    """The server's stop cause for one selected draw (stop_causes.join_row: one response ID, a
    complete Chat stream, a unique request_done record whose finish agrees with the wire). Every
    row goes through the join; a stream-error row has no complete stream, so it is unattributed
    and the verdict incomplete until the fault is understood."""
    import stop_causes

    try:
        return stop_causes.join_row(lines, completions, seen_ids=seen_ids)["stop_cause"]
    except ValueError as error:
        code = "stop_cause_mismatch" if "disagrees" in str(error) else "stop_cause_unattributed"
        raise RowError(code) from None
    except (KeyError, TypeError):
        raise RowError("stop_cause_unattributed") from None
