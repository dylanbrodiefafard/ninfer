#!/usr/bin/env python3
"""Evaluate the server's idle log (--kv-idle-log, version 2) and replay other idle times over it.

  report LOG              what happened: pauses by ending, moves, returns, waits, cache shortage
  replay LOG [settings]   the same traffic under other idle times or another expert floor
  sweep LOG [settings]    replay for every combination of comma-separated values

A replay first runs with the recorded settings and must reproduce at least 99% of the recorded
moves (same chat and idle phase, within five seconds), separately for moves by idle time and moves
for a waiting request, so that many of one kind cannot hide errors in the other; otherwise it prints the differences and no
result. A session with missing or contradictory records is left out with its reason; if no session is
left, or --session names such a one, the command fails. What the log cannot answer is listed under "Not
covered".

The replay takes the return times, the demand and the pages of running requests as recorded. It
follows src/runtime/engine/idle_lane_policy.h. By time, the newest idle chat stays, the longest idle
of the due ones goes first, and one copy runs at a time. For a request that needs a lane or pages,
chats leave in the order of retained_lane_precedes, without an exemption. The extents free for the cache are the recorded
ones, changed by as many whole extents as the free pages differ from the recording. Copy and restore times of moves that did not happen come from the measured rates.

The log is use data: keep it on the host. Standard library only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VERSION = 2
# A move counts as reproduced if the replay decides it within this time of the server, which acts
# only between rounds and prefill chunks; a chunk of 16,384 tokens can take about three seconds.
MATCH_MS = 5000.0
REQUIRED_MATCH = 0.99
# Pairs that name different causes confirm the time rule only beside many more that agree on it.
MIXED_ALLOWED = 2
MIXED_SHARE = 0.05
# `state` lines come every 10 s while a chat runs or is idle in VRAM; a longer silence is a gap.
SILENCE_MS = 30_000.0
QUEUED_MS = 1000.0
RETURN_WINDOWS_S = (5, 15, 60)

ENDINGS = ("text", "tool", "limit", "cancelled", "error")
TIME_REASONS = ("normal", "floor")
PRESSURE_REASONS = ("lane", "pages")
CHEAP_RECOMPUTE_TOKENS = 16384  # kCheapRecomputeTokens

# The log, one JSON object per line. RecordLog writes {"type":"session","version":2} first and
# {"type":"drops","count":N} after losses and at the end. All other records hold `seq` (from 1 per
# session, dropped records included), `t_ms` (monotonic) and the pool after the event:
# `free_extents` (free or held by the cache), `cache_extents`, `demand_extents` and `free_pages`
# (reserved by no request and held by no idle chat). An unknown value is null or absent.
#
# settings  wall_time_ms, idle_text_s, idle_tool_s, idle_floor_s, floor_extents, headroom_extents,
#           extent_tokens, extents, page_tokens, page_bytes, state_bytes, pool_pages, lanes,
#           ram_bytes, disk_bytes; a full copy holds state_bytes + pages * page_bytes
# begin     chat, phase (the idle phase it ends, 0 for a new chat), lane, prompt_tokens,
#           reused_tokens, arrived_ms (of the request, on the clock of t_ms), reserved_pages, source,
#           copy_running; from RAM or SSD restored_bytes, restore_us and wait_us (admission to the
#           end of the restore), disposable. Two kinds of new chats, phase 0, read another's state:
#           - It leaves that state where it is (a disposable fork, or a second use of a copy):
#             `parent` is the other chat, source tells where the state was read. If the parent had to
#             give its lane to the fork, its move comes first and source is ram. A copy can also be
#             read while its own chat runs or is idle in VRAM, for example an older state after an
#             edit. It is read under any setting, so that restore is not counted, and the idle time
#             of the parent goes on
#           - It takes over the lane of an idle chat and reuses the start of its state in place:
#             `replaces` is the other chat, whose move with reason lane comes first; source is vram
#           A state that belongs to no chat of the session (a shared system prompt, or a copy from
#           before the start) has source new and no parent; reused_tokens shows the reuse
# resize    chat, lane, reserved_pages: 0 while a running chat is suspended to RAM and holds no lane;
#           on resume the new lane and pages
# idle      chat, phase (from 1), lane, tokens, pages (0 if no state was kept), disposable, idle_tick
#           (grows each time a chat's state becomes idle in VRAM: its request finished or was
#           cancelled, or the server kept it at shutdown; the smallest has been idle longest, and a
#           chat that ran must show a larger one than every record before it), saved (none, durable
#           or failed: whether a state too large for RAM is on SSD). A fork that read a chat in VRAM
#           is followed by a new idle phase of that chat, which keeps its ending and its idle_tick
# ending    chat, phase, ending: how the reply ended, once known; without it the phase counts as text
# saved     chat, phase, saved: the value changed while the chat is idle in VRAM
# move      chat, phase, lane, idle_ms (at the decision), reason (what started the attempt, also if a
#           request overtakes a timed one), target, bytes, copy_us (decision to end), result; written
#           at the end of the attempt, `returned` just before the begin
# forget    chat, phase, since_idle_ms: the last copy is gone, also after a move to `dropped`
# state     running, waiting: every 10 s while a chat runs or is idle in VRAM, and at most once per
#           second when an expiry check finds the rule's step changed
# stop      idle_chats, reason: server, or limit for a log that reached its size limit while the
#           server ran on; chats still idle then are open, not lost
#
# COMMON and FIELDS name what the evaluation reads.
COMMON = ("seq", "t_ms", "free_extents", "demand_extents", "free_pages")
FIELDS = {
    "settings": (
        "idle_text_s",
        "idle_tool_s",
        "idle_floor_s",
        "floor_extents",
        "headroom_extents",
        "extent_tokens",
        "extents",
        "page_tokens",
        "page_bytes",
        "state_bytes",
        "lanes",
        "ram_bytes",
    ),
    "begin": (
        "chat",
        "phase",
        "arrived_ms",
        "reused_tokens",
        "source",
        "reserved_pages",
        "disposable",
    ),
    "resize": ("chat", "reserved_pages"),
    "idle": ("chat", "phase", "tokens", "pages", "disposable", "idle_tick", "saved"),
    "ending": ("chat", "phase", "ending"),
    "saved": ("chat", "phase", "saved"),
    "move": ("chat", "phase", "idle_ms", "reason", "target", "bytes", "copy_us", "result"),
    "forget": ("chat", "phase"),
    "state": (),
    "stop": (),
}
RESTORE_FIELDS = ("restored_bytes", "restore_us", "wait_us")  # of a begin from RAM or SSD
VALUES = {
    "source": ("new", "vram", "ram", "ssd", "lost"),
    "ending": ENDINGS,
    "saved": ("none", "durable", "failed"),
    "reason": TIME_REASONS + PRESSURE_REASONS,
    "target": ("ram", "ssd", "dropped"),
    "result": ("done", "failed", "returned"),
}

Event = dict[str, Any]
PhaseKey = tuple[int, int]  # chat, idle phase


class LogError(Exception):
    """The log cannot support an evaluation."""


@dataclass(frozen=True)
class Settings:
    """The idle times in seconds, and the expert floor in extents. text_s 0 disables expiry."""

    text_s: float
    tool_s: float
    floor_s: float
    floor_extents: int

    def error(self) -> str | None:
        if min(self.text_s, self.tool_s, self.floor_s, self.floor_extents) < 0:
            return "times and floor cannot be negative"
        if self.text_s and self.floor_s > min(self.text_s, self.tool_s):
            return "the time below the floor exceeds another one"
        if not self.text_s and self.floor_extents:
            return "a floor needs idle expiry"
        return None


@dataclass
class Phase:
    """One recorded idle phase whose state was kept."""

    since: float
    tokens: int
    pages: int
    disposable: bool
    ending: str = "text"
    end: float | None = None
    arrived: float | None = None  # of the request that ended it
    how: str = "open"  # open, returned, forked or forgotten
    attempts: list[Event] = field(default_factory=list)


@dataclass
class Session:
    number: int
    start: Event
    events: list[Event]
    phases: dict[PhaseKey, Phase]
    stopped: bool

    @property
    def settings(self) -> Settings:
        s = self.start
        return Settings(s["idle_text_s"], s["idle_tool_s"], s["idle_floor_s"], s["floor_extents"])

    @property
    def extent_pages(self) -> int:
        return self.start["extent_tokens"] // self.start["page_tokens"]

    def copy_bytes(self, pages: int) -> int:
        return self.start["state_bytes"] + pages * self.start["page_bytes"]


# Reading and checking


def split_sessions(path: Path) -> list[list[tuple[int, Event | None]]]:
    """The numbered lines of each session; None stands for a torn line."""
    sessions: list[list[tuple[int, Event | None]]] = []
    with path.open(encoding="utf-8", errors="replace") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            event: Event | None = None
            try:
                value = json.loads(line)
                if isinstance(value, dict) and "type" in value:
                    event = {name: v for name, v in value.items() if v is not None}
            except json.JSONDecodeError:
                pass
            if event is not None and event["type"] == "session":
                sessions.append([])
            elif not sessions:
                raise LogError(f"line {number}: the log does not begin with a session line")
            sessions[-1].append((number, event))
    if not sessions:
        raise LogError("the log is empty")
    return sessions


def check_fields(event: Event, line: int) -> None:
    fields = FIELDS.get(event["type"])
    if fields is None:
        raise LogError(f"line {line}: unknown record type {event['type']!r}")
    if event["type"] == "begin":
        fields += RESTORE_FIELDS if event.get("source") in ("ram", "ssd") else ()
        fields += tuple(name for name in ("parent", "replaces") if name in event)
    for name in COMMON + fields:
        if name not in event:
            raise LogError(f"line {line}: {event['type']} without {name}")
        value = event[name]
        if name in VALUES:
            if value not in VALUES[name]:
                raise LogError(f"line {line}: unknown {name} {value!r}")
        elif name == "disposable":
            if not isinstance(value, bool):
                raise LogError(f"line {line}: {name} is not a boolean")
        elif isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise LogError(f"line {line}: {name} is not a number of at least zero")


class Checker:
    """Follows the recorded state and raises LogError where records must be missing."""

    def __init__(self, start: Event) -> None:
        self.start = start
        self.phases: dict[PhaseKey, Phase] = {}
        self.running: dict[int, int] = {}  # chat: reserved pages
        self.vram: dict[int, int] = {}  # idle chat: its phase, state in VRAM
        self.last_phase: dict[int, int] = {}
        self.forgotten: set[int] = set()
        self.ticks: dict[int, int] = {}  # idle chat in VRAM: its idle_tick
        self.newest_tick = 0

    def phase(self, event: Event) -> Phase:
        found = self.phases.get((event["chat"], event["phase"]))
        if found is None or found.end is not None:
            raise LogError(f"{event['type']} of a phase that is not open")
        return found

    def begin(self, event: Event) -> None:
        chat = event["chat"]
        if chat in self.running or chat in self.forgotten:
            raise LogError("begin of a chat that already runs or was forgotten")
        source, parent, replaced = event["source"], event.get("parent"), event.get("replaces")
        holder = chat if parent is None else parent
        if replaced is not None:
            if parent is not None or source != "vram" or replaced not in self.last_phase:
                raise LogError("begin takes over a lane without its chat")
            if replaced in self.running or replaced in self.vram:
                raise LogError("begin takes over the lane of a chat that has not left it")
        elif (source == "vram" or parent is None) and (source == "vram") != (holder in self.vram):
            raise LogError("begin contradicts where the chat's state was")
        if parent is not None and (parent not in self.last_phase or source in ("new", "lost")):
            raise LogError("begin of a fork without a parent's state")
        known = source != "new" and parent is None and replaced is None
        if known != (chat in self.last_phase):
            raise LogError("begin contradicts the chat's history")
        if event["phase"] != self.last_phase.get(chat, 0):
            raise LogError("begin does not end the chat's last idle phase")
        self.vram.pop(chat, None)
        if (chat, event["phase"]) in self.phases:
            phase = self.phase(event)
            phase.end, phase.how = event["t_ms"], "returned"
            phase.arrived = event["arrived_ms"]
        self.last_phase.setdefault(chat, 0)
        self.running[chat] = event["reserved_pages"]

    def resize(self, event: Event) -> None:
        if event["chat"] not in self.running:
            raise LogError("resize of a chat that does not run")
        self.running[event["chat"]] = event["reserved_pages"]

    def idle(self, event: Event) -> None:
        chat, number = event["chat"], event["phase"]
        ending = "text"
        if number != self.last_phase.get(chat, -1) + 1:
            raise LogError("the idle phases of a chat are not consecutive")
        if chat in self.vram:  # a fork read this chat and restarted its idle time
            previous = self.phases[chat, self.vram[chat]]
            previous.end, previous.how = event["t_ms"], "forked"
            ending = previous.ending
            if event["idle_tick"] != self.ticks[chat]:
                raise LogError("a fork changed the idle tick of the chat it read")
        elif chat not in self.running:
            raise LogError("idle of a chat that did not run")
        elif event["pages"] and event["idle_tick"] <= self.newest_tick:
            raise LogError("the idle tick of a chat that ran is not the newest")
        self.running.pop(chat, None)
        self.vram.pop(chat, None)
        self.ticks.pop(chat, None)
        self.last_phase[chat] = number
        if event["pages"]:
            self.vram[chat] = number
            self.ticks[chat] = event["idle_tick"]
            self.newest_tick = max(self.newest_tick, event["idle_tick"])
            self.phases[chat, number] = Phase(
                event["t_ms"],
                event["tokens"],
                event["pages"],
                event["disposable"],
                ending,
            )

    def in_vram(self, event: Event) -> Phase:
        phase = self.phase(event)
        if self.vram.get(event["chat"]) != event["phase"]:
            raise LogError(f"{event['type']} of a chat that is not idle in VRAM")
        return phase

    def ending(self, event: Event) -> None:
        key = (event["chat"], event["phase"])
        if key not in self.phases and self.last_phase.get(key[0]) == key[1]:
            return  # the reply left no state, so its ending decides nothing
        self.in_vram(event).ending = event["ending"]

    def saved(self, event: Event) -> None:
        self.in_vram(event)

    def move(self, event: Event) -> None:
        phase = self.in_vram(event)
        phase.attempts.append(event)
        if event["result"] == "done":
            del self.vram[event["chat"]]

    def forget(self, event: Event) -> None:
        if event["chat"] in self.vram:
            raise LogError("forget of a chat whose state is in VRAM")
        if self.last_phase.get(event["chat"]) != event["phase"] or event["chat"] in self.running:
            raise LogError("forget does not name the chat's last idle phase")
        if (event["chat"], event["phase"]) in self.phases:  # not after an idle without a state
            phase = self.phase(event)
            phase.end, phase.how = event["t_ms"], "forgotten"
        self.forgotten.add(event["chat"])

    def apply(self, event: Event) -> None:
        if event["type"] not in ("state", "stop"):
            getattr(self, event["type"])(event)
        used = sum(self.running.values()) + sum(self.phases[key].pages for key in self.vram.items())
        if event["free_pages"] + used != self.start["free_pages"]:
            raise LogError("the free pages do not match the recorded chats")


def read_session(number: int, lines: Sequence[tuple[int, Event | None]]) -> Session:
    header = lines[0][1]
    assert header is not None
    if header.get("version") != VERSION:
        raise LogError(f"version {header.get('version')} is not supported, only {VERSION}")
    lines = list(lines[1:])
    if lines and lines[-1][1] is None:
        lines.pop()  # a killed server tears its last line; nothing is missing before it
    events: list[Event] = []
    checker: Checker | None = None
    for line, event in lines:
        if event is None:
            raise LogError(f"line {line}: torn line inside the session")
        if event["type"] == "drops":
            if event.get("count") != 0:
                raise LogError(f"line {line}: the server dropped {event.get('count')} records")
            continue
        check_fields(event, line)
        if event["seq"] != len(events) + 1:
            raise LogError(f"line {line}: records are missing before number {event['seq']}")
        if (event["type"] == "settings") != (checker is None):
            raise LogError(f"line {line}: the session must hold one settings record, at its head")
        if checker is None:
            checker = Checker(event)
        else:
            silence = event["t_ms"] - events[-1]["t_ms"]
            if silence < 0:
                raise LogError(f"line {line}: the time runs backwards")
            if silence > SILENCE_MS and (checker.running or checker.vram):
                raise LogError(f"line {line}: {silence / 1000:.0f} s without a record before it")
            if events[-1]["type"] == "stop":
                raise LogError(f"line {line}: record after stop")
            try:
                checker.apply(event)
            except LogError as error:
                raise LogError(f"line {line}: {error}") from None
        events.append(event)
    if checker is None:
        raise LogError("the session holds no settings record")
    return Session(number, events[0], events, checker.phases, stopped=events[-1]["type"] == "stop")


def read_log(path: Path, wanted: Sequence[int]) -> list[Session]:
    """The usable sessions; prints which ones are left out, unless `wanted` names them."""
    raw = split_sessions(path)
    for number in wanted:
        if not 1 <= number <= len(raw):
            raise LogError(f"the log has {len(raw)} sessions, not a number {number}")
    sessions = []
    refused = []
    for number, lines in enumerate(raw, start=1):
        if wanted and number not in wanted:
            continue
        try:
            sessions.append(read_session(number, lines))
        except LogError as error:
            refused.append(f"session {number}: {error}")
    if refused and (wanted or not sessions):
        raise LogError("; ".join(refused))
    for reason in refused:
        print(f"left out: {reason}")
    return sessions


# Outcomes, recorded or replayed


@dataclass
class Move:
    key: PhaseKey
    decided: float
    reason: str
    ending: str
    target: str
    bytes: int
    copy_ms: float
    result: str
    returned_after_ms: float | None = None  # from the decision to the request, if moved


@dataclass
class Restore:
    ending: str
    bytes: int
    wait_ms: float | None  # None where no restore of this kind was measured


@dataclass
class Outcome:
    moves: list[Move] = field(default_factory=list)
    restores: list[Restore] = field(default_factory=list)
    duration_ms: float = 0.0
    below_floor_ms: float = 0.0
    # Extents missing below the floor and below demand plus headroom, times seconds.
    missing_floor: float = 0.0
    missing_demand: float = 0.0
    token_ms: dict[str, float] = field(default_factory=lambda: dict.fromkeys(ENDINGS, 0.0))
    peak_tokens: int = 0
    floor_expiries: int = 0
    gaps: dict[str, int] = field(default_factory=dict)

    def uncovered(self, what: str) -> None:
        self.gaps[what] = self.gaps.get(what, 0) + 1

    def pass_time(
        self,
        ms: float,
        lendable: int,
        demand: int,
        floor: int,
        held: Iterable[tuple[str, int]],
    ) -> None:
        if ms <= 0:
            return
        self.duration_ms += ms
        if lendable < floor:
            self.below_floor_ms += ms
            self.missing_floor += (floor - lendable) * ms / 1000
        self.missing_demand += max(0, demand - lendable) * ms / 1000
        total = 0
        for ending, tokens in held:
            self.token_ms[ending] += tokens * ms
            total += tokens
        self.peak_tokens = max(self.peak_tokens, total)

    def add(self, other: Outcome) -> None:
        self.moves += other.moves
        self.restores += other.restores
        for name in ("duration_ms", "below_floor_ms", "missing_floor", "missing_demand"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        for ending in ENDINGS:
            self.token_ms[ending] += other.token_ms[ending]
        self.peak_tokens = max(self.peak_tokens, other.peak_tokens)
        self.floor_expiries += other.floor_expiries
        for what, count in other.gaps.items():
            self.gaps[what] = self.gaps.get(what, 0) + count


def recorded_outcome(session: Session) -> Outcome:
    """What the server did, measured against its own floor."""
    outcome = Outcome()
    headroom = session.start["headroom_extents"]
    vram: dict[int, Phase] = {}
    away: dict[int, Move] = {}
    previous = session.start
    for event in session.events[1:]:
        outcome.pass_time(
            event["t_ms"] - previous["t_ms"],
            previous["free_extents"],
            previous["demand_extents"] + headroom,
            session.settings.floor_extents,
            ((phase.ending, phase.tokens) for phase in vram.values()),
        )
        previous = event
        kind = event["type"]
        if kind == "idle":
            vram.pop(event["chat"], None)
            if event["pages"]:
                vram[event["chat"]] = session.phases[event["chat"], event["phase"]]
        elif kind == "move":
            key = (event["chat"], event["phase"])
            phase = session.phases[key]
            move = Move(
                key,
                phase.since + event["idle_ms"],
                event["reason"],
                phase.ending,
                event["target"],
                event["bytes"],
                event["copy_us"] / 1000,
                event["result"],
            )
            outcome.moves.append(move)
            outcome.floor_expiries += event["reason"] == "floor"
            if event["result"] == "done":
                vram.pop(event["chat"])
                away[event["chat"]] = move
        elif kind == "begin":
            vram.pop(event["chat"], None)
            moved = away.pop(event["chat"], None)
            if moved:
                moved.returned_after_ms = max(0.0, event["arrived_ms"] - moved.decided)
                if event["source"] == "lost":
                    outcome.uncovered("returned after its last copy was lost")
            read = moved or away.get(event.get("parent"))
            if read and event["source"] in ("ram", "ssd"):
                outcome.restores.append(
                    Restore(read.ending, event["restored_bytes"], event["wait_us"] / 1000)
                )
    return outcome


# Replay


@dataclass
class Rates:
    """Median milliseconds per byte, by tier; a tier without a measurement is absent."""

    copy: dict[str, float]
    restore: dict[str, float]

    @staticmethod
    def measured(sessions: Sequence[Session]) -> Rates:
        copy: dict[str, list[float]] = {}
        restore: dict[str, list[float]] = {}
        for event in itertools.chain.from_iterable(session.events for session in sessions):
            if event["type"] == "move" and event["result"] == "done" and event["bytes"]:
                copy.setdefault(event["target"], []).append(
                    event["copy_us"] / 1000 / event["bytes"]
                )
            elif event["type"] == "begin" and event.get("restored_bytes"):
                restore.setdefault(event["source"], []).append(
                    event["restore_us"] / 1000 / event["restored_bytes"]
                )
        return Rates(
            {tier: statistics.median(values) for tier, values in copy.items()},
            {tier: statistics.median(values) for tier, values in restore.items()},
        )


@dataclass
class IdleChat:
    """A chat idle in VRAM; `order` is its idle recency."""

    key: PhaseKey
    since: float
    order: int
    ending: str
    disposable: bool
    tokens: int
    pages: int
    idle_tick: int
    saved: str
    not_before: float | None = None  # the retry after a failed copy
    attempts: int = 0

    def release_order(self) -> tuple[bool, int, int]:
        """retained_lane_precedes: the smallest leaves first for a waiting request."""
        cost = 1 + ("durable", "none", "failed").index(self.saved)
        if self.tokens < CHEAP_RECOMPUTE_TOKENS:
            cost = 0
        return not self.disposable, cost, self.idle_tick


@dataclass
class Copy:
    chat: int
    move: Move
    done: float


class Replay:
    """The idle rule with `settings` over one session's recorded traffic."""

    def __init__(self, session: Session, settings: Settings, rates: Rates) -> None:
        self.session = session
        self.settings = settings
        self.rates = rates
        self.outcome = Outcome()
        self.now = session.start["t_ms"]
        self.line = session.start  # the pool state in force
        self.idle: dict[int, IdleChat] = {}
        self.out: dict[int, Move] = {}  # chats whose state left VRAM
        self.recorded: dict[int, int] = {}  # pages of the chats idle in VRAM in the recording
        self.running: dict[int, int] = {}
        self.copy: Copy | None = None
        self.order = 0

    def run(self) -> Outcome:
        for event in self.session.events[1:]:
            self.advance(event["t_ms"])
            self.apply(event)
        for chat in self.idle.values():
            if self.session.phases[chat.key].how != "forgotten":
                self.outcome.uncovered("still idle in VRAM at the end of the log")
        return self.outcome

    # Pool state

    def extra_pages(self) -> int:
        """Pages idle chats hold here beyond those of the recording."""
        return sum(chat.pages for chat in self.idle.values()) - sum(self.recorded.values())

    def lendable(self) -> int:
        """The recorded free extents plus the difference in whole extents of free pages.

        The recorded count stays the base because it also reflects how the pages lie in the pool.
        """
        recorded = self.line["free_pages"]
        size = self.session.extent_pages
        change = (recorded - self.extra_pages()) // size - recorded // size
        return min(max(self.line["free_extents"] + change, 0), self.session.start["extents"])

    # The rule between two records

    def ready(self, chat: IdleChat, below: bool) -> float:
        if chat.not_before is not None:
            return chat.not_before
        times = self.settings
        wait = times.floor_s if below else times.tool_s if chat.ending == "tool" else times.text_s
        return chat.since + wait * 1000

    def next_expiry(self) -> tuple[float, int, str] | None:
        """When the next chat leaves if nothing else happens, which one, and why."""
        if not self.settings.text_s or len(self.idle) < 2:
            return None
        lendable = self.lendable()
        below = lendable < self.settings.floor_extents
        if (
            not below
            and lendable >= self.line["demand_extents"] + self.session.start["headroom_extents"]
        ):
            return None
        newest = max(self.idle, key=lambda chat: self.idle[chat].order)
        due = {
            chat: max(self.now, self.ready(entry, below))
            for chat, entry in self.idle.items()
            if chat != newest
        }
        when = min(due.values())
        chat = min((c for c in due if due[c] == when), key=lambda c: self.idle[c].order)
        return when, chat, "floor" if below else "normal"

    def advance(self, until: float) -> None:
        while True:
            expiry = None if self.copy else self.next_expiry()
            when = self.copy.done if self.copy else expiry[0] if expiry else until
            step = min(max(when, self.now), until)
            self.outcome.pass_time(
                step - self.now,
                self.lendable(),
                self.line["demand_extents"] + self.session.start["headroom_extents"],
                self.settings.floor_extents,
                ((chat.ending, chat.tokens) for chat in self.idle.values()),
            )
            self.now = step
            if when >= until:
                return
            if self.copy:
                self.finish_copy()
            elif expiry:
                self.outcome.floor_expiries += expiry[2] == "floor"
                self.start_copy(expiry[1], expiry[2])

    # Moves

    def new_move(self, chat: int, reason: str) -> Move:
        entry = self.idle[chat]
        if entry.disposable:
            return Move(entry.key, self.now, reason, entry.ending, "dropped", 0, 0.0, "done")
        size = self.session.copy_bytes(entry.pages)
        target = "ram" if size <= self.session.start["ram_bytes"] else "ssd"
        attempts = self.session.phases[entry.key].attempts
        if entry.attempts < len(attempts):
            measured = attempts[entry.attempts]["copy_us"] / 1000
        else:
            rate = self.rates.copy.get(target)
            if rate is None:
                self.outcome.uncovered(f"moved to {target.upper()}, whose copy time is unmeasured")
            measured = size * (rate or 0.0)
        return Move(entry.key, self.now, reason, entry.ending, target, size, measured, "done")

    def start_copy(self, chat: int, reason: str) -> None:
        move = self.new_move(chat, reason)
        self.outcome.moves.append(move)
        self.copy = Copy(chat, move, self.now + move.copy_ms)
        if move.target == "dropped":
            self.finish_copy()

    def finish_copy(self) -> None:
        assert self.copy is not None
        chat, move, self.copy = self.copy.chat, self.copy.move, None
        entry = self.idle[chat]
        attempts = self.session.phases[entry.key].attempts
        failed = entry.attempts < len(attempts) and attempts[entry.attempts]["result"] == "failed"
        entry.attempts += 1
        if failed:
            move.result = "failed"
            entry.not_before = self.now + self.settings.text_s * 1000
            if move.target == "ssd":
                entry.saved = "failed"
            return
        self.leave(chat, move)

    def leave(self, chat: int, move: Move) -> None:
        del self.idle[chat]
        self.out[chat] = move
        in_ram = sum(m.bytes for m in self.out.values() if m.target == "ram")
        if in_ram > self.session.start["ram_bytes"]:
            self.outcome.uncovered(
                "moved while the RAM tier was full; its return is slower or lost"
            )

    def make_room(self, source: int | None = None) -> None:
        """Evicts for a request that has its lane and pages in the record, sparing a fork's source
        while others can leave."""
        while True:
            lanes = sum(1 for pages in self.running.values() if pages) + len(self.idle)
            if lanes > self.session.start["lanes"]:
                reason = "lane"
            elif self.line["free_pages"] < self.extra_pages():
                reason = "pages"
            else:
                return
            if not self.idle:
                self.outcome.uncovered("request that would have waited for running ones")
                return
            chat = min(self.idle, key=lambda c: (c == source, self.idle[c].release_order()))
            self.evict(chat, reason)

    def evict(self, chat: int, reason: str) -> None:
        if self.copy and self.copy.chat == chat:
            move, self.copy = self.copy.move, None
        else:
            move = self.new_move(chat, reason)
            self.outcome.moves.append(move)
        self.leave(chat, move)

    # Records

    def apply(self, event: Event) -> None:
        kind = event["type"]
        if kind == "begin":
            self.begin(event)
        elif kind == "resize":
            self.running[event["chat"]] = event["reserved_pages"]
        elif kind == "idle":
            self.became_idle(event)
        elif kind in ("ending", "saved"):
            entry = self.idle.get(event["chat"])
            if entry and entry.key[1] == event["phase"]:
                setattr(entry, kind, event[kind])
        elif kind == "move" and event["result"] == "done":
            del self.recorded[event["chat"]]
        elif kind == "forget":
            if event["chat"] in self.idle:
                self.outcome.uncovered("kept in VRAM past the point where the server forgot it")
            self.out.pop(event["chat"], None)
        self.line = event
        if kind in ("begin", "resize"):
            parent = (
                None if kind == "resize" or self.reads_copy_beside(event) else event.get("parent")
            )
            in_vram = parent in self.idle
            self.make_room(parent)
            if in_vram and parent in self.out:  # the fork got its parent's lane
                self.restore(self.out[parent], event)

    def begin(self, event: Event) -> None:
        chat, parent = event["chat"], event.get("parent")
        self.recorded.pop(chat, None)
        self.running[chat] = event["reserved_pages"]
        if self.copy and self.copy.chat == chat:
            self.copy.move.result = "returned"
            self.copy = None
        self.idle.pop(chat, None)
        moved = self.out.pop(chat, None)
        if moved:
            moved.returned_after_ms = max(0.0, event["arrived_ms"] - moved.decided)
            self.restore(moved, event)
        replaced = event.get("replaces")
        if self.reads_copy_beside(event):
            return
        if (
            parent in self.idle
            and event["source"] in ("ram", "ssd")
            and event["reused_tokens"] < self.idle[parent].tokens
        ):
            self.outcome.uncovered(
                "read a shorter copy of a chat that is still in VRAM here, taken as read there"
            )
        if parent in self.idle and not event["disposable"]:
            # The server read a copy; an ordinary request takes over the lane of a chat in VRAM.
            replaced, parent = parent, None
        if replaced in self.idle:
            self.evict(replaced, "lane")
        elif replaced in self.out:
            self.restore(self.out[replaced], event)
        if parent in self.idle:  # a fork restarts its parent's idle time
            self.order += 1
            self.idle[parent].since, self.idle[parent].order = self.now, self.order
            self.idle[parent].not_before = None
            if self.copy and self.copy.chat == parent:
                self.copy.move.result = "returned"
                self.copy = None
        elif parent in self.out:  # the fork reads the copy, the parent stays out
            self.restore(self.out[parent], event)

    def reads_copy_beside(self, event: Event) -> bool:
        """Whether the request read a copy although its chat was idle in VRAM in the recording.

        Then VRAM did not hold what the request needed, and it reads the copy under any setting.
        """
        return event["source"] in ("ram", "ssd") and event.get("parent") in self.recorded

    def restore(self, moved: Move, event: Event) -> None:
        if moved.target == "dropped":
            self.outcome.uncovered("returned after its disposable state was dropped")
            return
        if event["source"] == "lost":
            self.outcome.uncovered("returned after its last copy was lost")
            return
        if event["source"] in ("ram", "ssd"):
            wait = event["wait_us"] / 1000
        else:
            rate = self.rates.restore.get(moved.target)
            wait = None if rate is None else moved.bytes * rate
        self.outcome.restores.append(Restore(moved.ending, moved.bytes, wait))

    def became_idle(self, event: Event) -> None:
        chat = event["chat"]
        self.running.pop(chat, None)
        self.recorded.pop(chat, None)
        if not event["pages"]:
            self.idle.pop(chat, None)
            return
        self.recorded[chat] = event["pages"]
        key = (chat, event["phase"])
        if chat in self.out:  # a forked parent that is out here
            return
        ending = self.idle[chat].ending if chat in self.idle else "text"
        self.order += 1
        self.idle[chat] = IdleChat(
            key,
            event["t_ms"],
            self.order,
            ending,
            event["disposable"],
            event["tokens"],
            event["pages"],
            event["idle_tick"],
            event["saved"],
        )


def replay_all(sessions: Sequence[Session], settings: Settings | None, rates: Rates) -> Outcome:
    """The sum over the sessions; settings None means each session's own."""
    total = Outcome()
    for session in sessions:
        total.add(Replay(session, settings or session.settings, rates).run())
    return total


def by_time(move: Move) -> bool:
    return move.reason in TIME_REASONS


@dataclass
class SelfCheck:
    """Pairs of session number and move, by where the move happened."""

    matched: list[tuple[int, Move]] = field(default_factory=list)
    # The same departure, but one side names the idle time and the other a request.
    mixed: list[tuple[int, Move]] = field(default_factory=list)
    recorded_only: list[tuple[int, Move]] = field(default_factory=list)
    replay_only: list[tuple[int, Move]] = field(default_factory=list)

    def counts(self, time_rule: bool) -> tuple[int, int]:
        """Reproduced moves and all moves, of the idle times or of waiting requests."""
        matched, *others = (
            sum(by_time(move) == time_rule for _, move in moves)
            for moves in (self.matched, self.recorded_only, self.replay_only)
        )
        return matched, matched + sum(others)

    @property
    def time_rule_confirmed(self) -> bool:
        """False if mixed pairs could hide that the server's timer acts late or never."""
        matched, _ = self.counts(True)
        allowed = max(MIXED_ALLOWED, MIXED_SHARE * matched)
        return not self.mixed or (matched > 0 and len(self.mixed) <= allowed)

    @property
    def valid(self) -> bool:
        return all(
            matched >= REQUIRED_MATCH * total for matched, total in map(self.counts, (True, False))
        )


def same_decision(recorded: Move, replayed: Move) -> bool:
    """Whether both are the same departure, decided at about the same time.

    A request can overtake a timed move at any moment of its copy, so one side may name the idle time
    and the other the request, provided that the idle time came first. Whether a chat came back just
    before or after the end of its copy does not count either.
    """
    if recorded.key != replayed.key or abs(replayed.decided - recorded.decided) > MATCH_MS:
        return False
    if by_time(recorded) == by_time(replayed):
        return True
    timed, forced = (recorded, replayed) if by_time(recorded) else (replayed, recorded)
    return timed.decided <= forced.decided + 1  # recorded times are whole milliseconds


def self_check(sessions: Sequence[Session], rates: Rates) -> SelfCheck:
    """Compares the replay with the recorded settings to the recorded moves, both ways."""
    check = SelfCheck()
    for session in sessions:
        left = Replay(session, session.settings, rates).run().moves
        for move in recorded_outcome(session).moves:
            same = [candidate for candidate in left if same_decision(move, candidate)]
            if same:
                replayed = min(same, key=lambda c: by_time(c) != by_time(move))
                left.remove(replayed)
                agreed = by_time(replayed) == by_time(move)
                (check.matched if agreed else check.mixed).append((session.number, move))
            else:
                check.recorded_only.append((session.number, move))
        check.replay_only += [(session.number, move) for move in left]
    return check


# Output


def table(rows: Sequence[Sequence[str]]) -> None:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        first, *rest = (cell.rjust(width) for cell, width in zip(row, widths, strict=True))
        print("  " + "  ".join([row[0].ljust(widths[0]), *rest]) if first else "")


def wait_cells(restores: Sequence[Restore]) -> list[str]:
    known = [r.wait_ms for r in restores if r.wait_ms is not None]
    if len(known) < len(restores):
        return ["unknown", "unknown"]
    return [f"{sum(known) / 1000:.2f}", f"{max(known, default=0.0):.0f}"]


def outcome_cells(outcome: Outcome, endings: Sequence[str]) -> list[str]:
    """The cells that can be split by the ending of the last reply."""
    moves = [m for m in outcome.moves if m.ending in endings]
    done = [m for m in moves if m.result == "done"]
    restores = [r for r in outcome.restores if r.ending in endings]
    back = [m.returned_after_ms for m in done if m.returned_after_ms is not None]
    held = sum(outcome.token_ms[ending] for ending in endings)
    return [
        str(len(done)),
        "/".join(str(sum(ms <= window * 1000 for ms in back)) for window in RETURN_WINDOWS_S),
        str(len(moves) - len(done)),
        f"{sum(m.bytes for m in moves) / 1e9:.2f}",
        f"{sum(r.bytes for r in restores) / 1e9:.2f}",
        *wait_cells(restores),
        f"{held / outcome.duration_ms:,.0f}" if outcome.duration_ms else "-",
    ]


SPLIT_HEADER = [
    "moves",
    "back in " + "/".join(map(str, RETURN_WINDOWS_S)) + " s",
    "failed or cut short",
    "GB out",
    "GB back",
    "added wait s",
    "longest ms",
    "tokens held",
]


def print_outcome(outcome: Outcome) -> None:
    present = [
        ending
        for ending in ENDINGS
        if outcome.token_ms[ending] or any(m.ending == ending for m in outcome.moves)
    ]
    rows = [["last reply ended with", *SPLIT_HEADER]]
    rows += [[ending, *outcome_cells(outcome, [ending])] for ending in present]
    rows.append(["all", *outcome_cells(outcome, ENDINGS)])
    table(rows)
    reasons = {
        reason: sum(m.reason == reason and m.result == "done" for m in outcome.moves)
        for reason in TIME_REASONS + PRESSURE_REASONS
    }
    print("  moves by reason: " + ", ".join(f"{name} {n}" for name, n in reasons.items()))
    print(
        f"  below the floor: {outcome.below_floor_ms / 1000:.1f} s of "
        f"{outcome.duration_ms / 1000:.1f} s; missing extents x seconds: floor "
        f"{outcome.missing_floor:.1f}, demand {outcome.missing_demand:.1f}"
    )
    print(f"  most tokens held by idle chats at once: {outcome.peak_tokens:,}")


def coverage(
    sessions: Sequence[Session], outcomes: Sequence[Outcome], settings: Sequence[Settings]
) -> Iterator[str]:
    """What the log cannot answer about these outcomes."""
    phases = [phase for session in sessions for phase in session.phases.values()]
    for ending in ("text", "tool"):
        if not any(phase.ending == ending for phase in phases):
            yield f"no idle phase follows a reply that ended with {ending}: its time is untested"
    unknown = sum(phase.how == "open" for phase in phases)
    if unknown:
        yield f"{unknown} idle phases were still open at the end: their pauses are at least that long"
    forgotten = sum(phase.how == "forgotten" for phase in phases)
    if forgotten:
        yield f"{forgotten} chats were forgotten: if they came back, they count as new chats"
    if any(s.floor_extents for s in settings) and not any(o.floor_expiries for o in outcomes):
        yield "no chat left below the floor: the log says nothing about the time below the floor"
    if not any(move.reason in TIME_REASONS for outcome in outcomes for move in outcome.moves):
        yield "no chat left by its idle time: the log says little about the idle times"
    queued = [
        event["t_ms"] - event["arrived_ms"]
        for session in sessions
        for event in session.events
        if event["type"] == "begin" and event["t_ms"] - event["arrived_ms"] > QUEUED_MS
    ]
    if queued:
        yield (
            f"{len(queued)} requests began more than {QUEUED_MS / 1000:g} s after their arrival, at "
            f"most {max(queued) / 1000:.1f} s: other times would change that wait, the replay does not"
        )
    if any(r.wait_ms is None for outcome in outcomes for r in outcome.restores):
        yield "some restores are of a kind that was never measured: the added wait is unknown"
    if any(not session.stopped for session in sessions):
        yield "a session has no stop record: it is evaluated up to its last line"
    worst: dict[str, int] = {}
    for outcome in outcomes:
        for what, count in outcome.gaps.items():
            worst[what] = max(worst.get(what, 0), count)
    for what, count in worst.items():
        yield f"{count} x {what}" + (" (most in one combination)" if len(outcomes) > 1 else "")


def print_coverage(lines: Iterable[str], replayed: bool = True) -> None:
    listed = list(lines)
    if replayed:
        print(
            "\nWith other settings the free extents are an approximation: pages that idle chats hold "
            "more or\nless than recorded are taken to lie together."
        )
    print("\nNot covered:" if listed else "\nNot covered: nothing noted")
    for line in listed:
        print(f"  - {line}")


def print_pauses(sessions: Sequence[Session]) -> None:
    rows = [
        ["last reply ended with", "phases", "returned", "median s", "90% s", "longest s", "open"]
    ]
    phases = [phase for session in sessions for phase in session.phases.values()]
    for ending in ENDINGS:
        mine = [phase for phase in phases if phase.ending == ending]
        if not mine:
            continue
        pauses = sorted(
            max(0.0, phase.arrived - phase.since) / 1000
            for phase in mine
            if phase.arrived is not None
        )
        cells = ["-"] * 3
        if pauses:
            tenth = pauses[min(len(pauses) - 1, int(0.9 * len(pauses)))]
            cells = [f"{v:.1f}" for v in (statistics.median(pauses), tenth, pauses[-1])]
        still = sum(phase.how in ("open", "forgotten") for phase in mine)
        rows.append([ending, str(len(mine)), str(len(pauses)), *cells, str(still)])
    table(rows)


def describe(settings: Settings) -> str:
    return (
        f"text {settings.text_s:g} s, tool {settings.tool_s:g} s, below the floor "
        f"{settings.floor_s:g} s, floor {settings.floor_extents} extents"
    )


def report(sessions: Sequence[Session]) -> int:
    total = Outcome()
    for session in sessions:
        s = session.start
        print(
            f"session {session.number}: {describe(session.settings)}, headroom "
            f"{s['headroom_extents']}, pool {s['extents']} extents, {s['lanes']} lanes"
        )
        total.add(recorded_outcome(session))
    print("\nPauses")
    print_pauses(sessions)
    print("\nRecorded")
    print_outcome(total)
    print_coverage(
        coverage(sessions, [total], [session.settings for session in sessions]), replayed=False
    )
    return 0


def checked_rates(sessions: Sequence[Session]) -> Rates | None:
    """The measured rates if the replay reproduces the recording, else None and the reasons."""
    rates = Rates.measured(sessions)
    check = self_check(sessions, rates)
    parts = (
        "{} of {} moves {}".format(*check.counts(time_rule), name)
        for time_rule, name in ((True, "by idle time"), (False, "for a waiting request"))
    )
    print(
        "self-check: reproduced "
        + " and ".join(parts)
        + f"; {len(check.mixed)} more by idle time on one side and for a request on the other"
    )
    if not check.time_rule_confirmed:
        print(
            "TIME RULE NOT CONFIRMED: too many of these pairs beside the agreeing moves by idle time; "
            "a\nserver whose timer acts late or never would look the same"
        )
    if check.valid:
        return rates
    print(f"NOT VALID: less than {REQUIRED_MATCH:.0%}, so no replay is shown. Differences:")
    for title, moves in (("server only", check.recorded_only), ("replay only", check.replay_only)):
        for number, move in moves[:10]:
            chat, phase = move.key
            print(
                f"  {title}: session {number}, chat {chat} phase {phase}, {move.reason}, "
                f"{move.result}, at {move.decided / 1000:.1f} s"
            )
        if len(moves) > 10:
            print(f"  {title}: {len(moves) - 10} more")
    return None


def combinations(sessions: Sequence[Session], args: argparse.Namespace) -> Iterator[Settings]:
    """Every combination of the given values; what is not given stays as recorded."""
    first = sessions[0].start
    if any(
        s.settings != sessions[0].settings or s.start["extent_tokens"] != first["extent_tokens"]
        for s in sessions
    ):
        raise LogError("the sessions ran with different settings: choose some with --session")
    base = sessions[0].settings
    extent_tokens = first["extent_tokens"]
    floors = [base.floor_extents]
    if args.floor is not None:
        floors = [-(-tokens // extent_tokens) for tokens in args.floor]
    for values in itertools.product(
        args.normal or [base.text_s],
        args.tool or [base.tool_s],
        args.floor_timeout or [base.floor_s],
        floors,
    ):
        yield Settings(*values)


def replay(sessions: Sequence[Session], args: argparse.Namespace) -> int:
    settings = list(combinations(sessions, args))
    if len(settings) != 1:
        raise LogError("replay takes one value per option; use sweep for several")
    if error := settings[0].error():
        raise LogError(error)
    rates = checked_rates(sessions)
    if rates is None:
        return 1
    print(f"\nRecorded: {describe(sessions[0].settings)}")
    base = replay_all(sessions, None, rates)
    print_outcome(base)
    print(f"\nReplay: {describe(settings[0])}")
    outcome = replay_all(sessions, settings[0], rates)
    print_outcome(outcome)
    print_coverage(coverage(sessions, [outcome], settings))
    return 0


def sweep(sessions: Sequence[Session], args: argparse.Namespace) -> int:
    settings = list(combinations(sessions, args))
    usable = [s for s in settings if s.error() is None]
    if not usable:
        raise LogError("no combination is allowed: the time below the floor may not exceed another")
    rates = checked_rates(sessions)
    if rates is None:
        return 1
    print()
    header = ["text/tool/floor s, extents", *SPLIT_HEADER, "below floor s", "missing demand"]
    rows = [header]
    outcomes = []
    for s in usable:
        outcome = replay_all(sessions, s, rates)
        outcomes.append(outcome)
        rows.append(
            [
                f"{s.text_s:g}/{s.tool_s:g}/{s.floor_s:g}, {s.floor_extents}",
                *outcome_cells(outcome, ENDINGS),
                f"{outcome.below_floor_ms / 1000:.1f}",
                f"{outcome.missing_demand:.1f}",
            ]
        )
    table(rows)
    print("  Each row counts the time below its own floor; missing demand compares all rows.")
    if len(usable) < len(settings):
        print(f"  {len(settings) - len(usable)} combinations are not allowed and left out.")
    print_coverage(coverage(sessions, outcomes, usable))
    return 0


def numbers(text: str) -> list[int]:
    values = [int(part) for part in text.split(",")]
    if min(values) < 0:
        raise ValueError
    return values


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("report", "replay", "sweep"):
        command = commands.add_parser(name)
        command.add_argument("log", type=Path)
        command.add_argument(
            "--session",
            type=int,
            action="append",
            default=[],
            help="evaluate only this session of the file, counted from 1; repeatable",
        )
        if name == "report":
            continue
        many = ", comma-separated" if name == "sweep" else ""
        command.add_argument("--normal", type=numbers, help=f"seconds after a text ending{many}")
        command.add_argument("--tool", type=numbers, help=f"seconds after a tool call{many}")
        command.add_argument(
            "--floor-timeout", type=numbers, help=f"seconds below the expert floor{many}"
        )
        command.add_argument(
            "--floor", type=numbers, help=f"expert floor in tokens, rounded up to extents{many}"
        )
    args = parser.parse_args(argv)
    try:
        sessions = read_log(args.log, args.session)
        if args.command == "report":
            return report(sessions)
        return (replay if args.command == "replay" else sweep)(sessions, args)
    except (LogError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
