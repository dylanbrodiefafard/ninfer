"""Replay, self-check and refusals of the idle-log evaluation on small invented logs."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tools.debug.kv_idle.analyze_idle_log import (
    LogError,
    Outcome,
    Rates,
    Replay,
    Session,
    Settings,
    main,
    read_log,
    recorded_outcome,
    same_decision,
    self_check,
)

EXTENT_PAGES = 10
POOL_PAGES = 100
# A copy of p pages holds 1000 * p bytes and takes p milliseconds out and p / 2 back.
PAGE_BYTES = 1000


class Log:
    """Writes a consistent log: the pool fields follow from the events."""

    def __init__(self, **settings) -> None:
        self.lines: list[dict] = [{"type": "session", "version": 2}]
        self.demand = 100
        self.pages: dict[int, int] = {}
        self.seq = 0
        self.tick = 0
        self.ticks: dict[int, int] = {}
        self.running: set[int] = set()
        self.settings = {
            "idle_text_s": 30,
            "idle_tool_s": 60,
            "idle_floor_s": 15,
            "floor_extents": 0,
            "headroom_extents": 0,
            "extent_tokens": 640,
            "extents": 10,
            "page_tokens": 64,
            "page_bytes": PAGE_BYTES,
            "state_bytes": 0,
            "lanes": 4,
            "ram_bytes": 10**9,
        } | settings
        self.add("settings", 0, **self.settings)

    def add(self, kind: str, seconds: float, **fields) -> Log:
        self.seq += 1
        free = POOL_PAGES - sum(self.pages.values())
        self.lines.append(
            {
                "type": kind,
                "seq": self.seq,
                "t_ms": round(seconds * 1000),
                "free_extents": free // EXTENT_PAGES,
                "cache_extents": 0,
                "demand_extents": self.demand,
                "free_pages": free,
                **fields,
            }
        )
        return self

    def begin(self, t, chat, pages, phase=0, source="new", **extra) -> Log:
        self.pages[chat] = pages
        self.running.add(chat)
        if source in ("ram", "ssd"):
            restore = pages * 500
            extra = {
                "restored_bytes": pages * PAGE_BYTES,
                "restore_us": restore,
                "wait_us": restore,
            } | extra
        fields = {
            "arrived_ms": round(t * 1000),
            "source": source,
            "reserved_pages": pages,
            "disposable": "parent" in extra,
            "reused_tokens": 0,
        } | extra
        return self.add("begin", t, chat=chat, phase=phase, **fields)

    def idle(
        self,
        t,
        chat,
        phase=1,
        pages=None,
        ending="text",
        disposable=False,
        tokens=None,
        saved="none",
    ) -> Log:
        self.pages[chat] = self.pages[chat] if pages is None else pages
        held = self.pages[chat]
        if chat in self.running:  # a fork that read an idle chat leaves its tick
            self.running.remove(chat)
            self.tick += 1
            self.ticks[chat] = self.tick
        self.add(
            "idle",
            t,
            chat=chat,
            phase=phase,
            tokens=held * 64 if tokens is None else tokens,
            pages=held,
            disposable=disposable,
            idle_tick=self.ticks[chat],
            saved=saved,
        )
        if ending != "text":
            self.add("ending", t, chat=chat, phase=phase, ending=ending)
        return self

    def move(self, t, chat, idle_s, phase=1, reason="normal", result="done", target="ram") -> Log:
        """`t` is the time of the decision; the record follows at the end of the copy."""
        pages = self.pages[chat] if target != "dropped" else 0
        if result == "done":
            self.pages[chat] = 0
        return self.add(
            "move",
            t + pages / 1000,
            chat=chat,
            phase=phase,
            idle_ms=round(idle_s * 1000),
            reason=reason,
            target=target,
            bytes=pages * PAGE_BYTES,
            copy_us=pages * 1000,
            result=result,
        )

    def quiet(self, start, end) -> Log:
        for t in range(start, end, 10):
            self.add("state", t)
        return self

    def write(self, path: Path, drops: int = 0, stop: float | None = None) -> Path:
        if stop is not None:
            self.add("stop", stop)
        lines = [*self.lines, {"type": "drops", "count": drops}]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        return path


def two_chats(first_ending: str = "text") -> Log:
    """Chat 1 is idle from 1 s, chat 2, the exempt one, from 2 s; chat 1 moves and returns at 50 s."""
    log = Log().begin(0, 1, 20).begin(0, 2, 10).idle(1, 1, ending=first_ending).idle(2, 2)
    log.quiet(10, 31)
    return log


def moved_at_30_back_at_50() -> Log:
    log = two_chats().move(31, 1, 30).quiet(40, 41)
    return log.begin(50, 1, 20, phase=1, source="ram").idle(52, 1, phase=2).quiet(60, 61)


def load(log: Log, path: Path, stop: float | None = 70) -> Session:
    return read_log(log.write(path / "idle.jsonl", stop=stop), [])[0]


def replayed(session: Session, *settings) -> Replay:
    replay = Replay(session, Settings(*settings), Rates.measured([session]))
    replay.run()
    return replay


def test_recorded_settings_reproduce_the_recording(tmp_path) -> None:
    session = load(moved_at_30_back_at_50(), tmp_path)
    check = self_check([session], Rates.measured([session]))
    # Chat 2 becomes due once chat 1 is the newest idle one, at 52 s, which the server did not do.
    assert check.counts(True) == (1, 2) and len(check.replay_only) == 1
    assert not check.valid

    log = moved_at_30_back_at_50()
    log.lines.pop()  # the state at 60 s
    log.seq -= 1
    session = load(log.move(52, 2, 50).quiet(60, 61), tmp_path)
    check = self_check([session], Rates.measured([session]))
    assert check.valid and len(check.matched) == 2

    recorded, own = recorded_outcome(session), replayed(session, 30, 60, 15, 0).outcome
    for outcome in (recorded, own):
        assert [move.key for move in outcome.moves] == [(1, 1), (2, 1)]
        assert outcome.moves[0].returned_after_ms == 19_000
        assert [r.wait_ms for r in outcome.restores] == [10]
        assert outcome.duration_ms == 70_000
        # Chat 1 holds 1280 tokens from 1 s to 31.02 s and from 52 s; chat 2 640 from 2 s to 52.01 s.
        assert outcome.token_ms["text"] == 1280 * (30_020 + 18_000) + 640 * 50_010


def test_longer_and_shorter_times(tmp_path) -> None:
    session = load(moved_at_30_back_at_50(), tmp_path)
    # Chat 1 stays its whole pause of 49 s; chat 2 is due only at 62 s, after 60 s.
    patient = replayed(session, 60, 60, 15, 0).outcome
    assert [(m.key, m.decided) for m in patient.moves] == [((2, 1), 62_000)]
    assert patient.restores == []
    eager = replayed(session, 5, 60, 5, 0).outcome
    assert [(m.key, m.decided) for m in eager.moves] == [((1, 1), 6_000), ((2, 1), 52_000)]
    assert eager.moves[0].returned_after_ms == 44_000
    # A switched-off rule moves nothing, and both chats are still idle at the end.
    off = replayed(session, 0, 60, 15, 0).outcome
    assert off.moves == []
    assert off.gaps == {"still idle in VRAM at the end of the log": 2}


def test_unmoved_chat_uses_the_measured_rates(tmp_path) -> None:
    log = two_chats("tool").begin(40, 1, 20, phase=1, source="vram").idle(41, 1, phase=2)
    session = load(log, tmp_path, stop=60)
    unmeasured = replayed(session, 30, 30, 15, 0).outcome
    assert unmeasured.moves[0].key == (1, 1)
    assert unmeasured.restores[0].wait_ms is None

    rates = Rates(copy={"ram": 1e-3}, restore={"ram": 0.5e-3})
    outcome = Replay(session, Settings(30, 30, 15, 0), rates).run()
    assert outcome.moves[0].copy_ms == pytest.approx(20)
    assert outcome.restores[0].wait_ms == pytest.approx(10)


def test_demand_and_floor_choose_the_step(tmp_path) -> None:
    log = Log(floor_extents=8)
    log.demand = 0  # demand is covered, so only the floor moves chats
    log.begin(0, 1, 20).begin(0, 2, 10).idle(1, 1, ending="tool").idle(2, 2).quiet(10, 11)
    log.move(16, 1, 15, reason="floor").quiet(20, 41)
    session = load(log, tmp_path, stop=50)
    assert self_check([session], Rates.measured([session])).valid
    recorded = recorded_outcome(session)
    # 70 free pages are 7 extents: one is missing until chat 1 has left.
    assert recorded.below_floor_ms == 16_020
    assert recorded.missing_floor == pytest.approx(16.02)
    assert replayed(session, 30, 60, 15, 8).outcome.below_floor_ms == 16_020
    # Seven extents reach a floor of seven, and nothing else asks for room.
    assert replayed(session, 30, 60, 15, 7).outcome.moves == []


def test_kept_pages_shrink_the_room_of_the_cache(tmp_path) -> None:
    log = Log(floor_extents=8)
    log.demand = 0
    log.begin(0, 1, 20).begin(0, 2, 10).idle(1, 1).idle(2, 2).quiet(10, 11)
    log.move(16, 1, 15, reason="floor").quiet(20, 61)
    session = load(log, tmp_path, stop=70)
    outcome = replayed(session, 40, 60, 40, 8).outcome
    assert [move.decided for move in outcome.moves] == [41_000]
    assert outcome.below_floor_ms == 41_020


def test_the_policy_order_matches_its_cpp_test(tmp_path) -> None:
    """The event times of tests/test_idle_lane_policy.cpp: lanes 0, 1 and 2 idle at 0, 5, 6 s."""
    log = Log(floor_extents=10)
    log.demand = 0
    for chat, start in ((1, 0), (2, 5), (3, 6)):
        log.begin(start, chat, 10).idle(start, chat)
    session = load(log.quiet(10, 61), tmp_path, stop=70)
    below = Replay(session, Settings(30, 60, 15, 10), Rates({"ram": 1e-3}, {})).run()
    assert [(m.key[0], m.decided) for m in below.moves] == [(1, 15_000), (2, 20_000)]


def test_failed_copy_waits_the_text_time(tmp_path) -> None:
    log = two_chats().move(31, 1, 30, result="failed").quiet(40, 61).move(61.02, 1, 60.02)
    session = load(log, tmp_path)
    check = self_check([session], Rates.measured([session]))
    assert check.valid and len(check.matched) == 2
    outcome = replayed(session, 10, 60, 10, 0).outcome
    assert [(m.decided, m.result) for m in outcome.moves] == [(11_000, "failed"), (21_020, "done")]


def test_return_during_the_copy(tmp_path) -> None:
    log = two_chats().move(31, 1, 30, result="returned")
    log.begin(31.02, 1, 20, phase=1, source="vram")
    session = load(log, tmp_path, stop=40)
    check = self_check([session], Rates.measured([session]))
    assert check.counts(True) == (1, 1)
    recorded = recorded_outcome(session)
    assert [move.result for move in recorded.moves] == ["returned"]
    assert recorded.restores == []


def test_waiting_requests_take_the_newest_idle_chat_too(tmp_path) -> None:
    log = Log().begin(0, 1, 40).idle(1, 1).move(2, 1, 1, reason="pages").begin(2.1, 2, 80)
    session = load(log, tmp_path, stop=10)
    assert self_check([session], Rates.measured([session])).valid
    assert [m.reason for m in replayed(session, 0, 0, 0, 0).outcome.moves] == ["pages"]


def test_suspended_chat_gives_up_its_lane(tmp_path) -> None:
    log = Log(lanes=2).begin(0, 1, 10).begin(0, 2, 10).idle(1, 1)
    log.pages[2] = 0
    log.add("resize", 2, chat=2, reserved_pages=0).begin(3, 3, 10)
    log.move(4, 1, 3, reason="lane")
    log.pages[2] = 10
    log.add("resize", 4.01, chat=2, lane=0, reserved_pages=10)
    session = load(log, tmp_path, stop=10)
    own = replayed(session, 30, 60, 15, 0).outcome
    assert [(m.key, m.decided, m.reason) for m in own.moves] == [((1, 1), 4_010, "lane")]
    assert self_check([session], Rates.measured([session])).valid


def test_server_may_act_a_prefill_chunk_late(tmp_path) -> None:
    session = load(two_chats().move(34.1, 1, 33.1).quiet(40, 41), tmp_path, stop=45)
    assert self_check([session], Rates.measured([session])).valid


def decisions(outcome: Outcome) -> list[tuple]:
    """The moves in order; the time only where the idle times decide it, not a request."""
    return [
        (m.key, m.reason, m.result, m.decided if m.reason in ("normal", "floor") else None)
        for m in outcome.moves
    ]


def test_policy_and_replay_agree_on_the_shared_events() -> None:
    """tests/test_idle_log_policy.cpp runs the server's rules over the same file."""
    sessions = read_log(Path(__file__).parent / "fixtures/kv_idle/policy_events.jsonl", [])
    for session in sessions:
        own = Replay(session, session.settings, Rates.measured([session])).run()
        assert decisions(own) == decisions(recorded_outcome(session)), session.number


def test_fork_restarts_its_parents_idle_time(tmp_path) -> None:
    log = Log().begin(0, 1, 20).begin(0, 2, 10).idle(1, 1).idle(2, 2).quiet(10, 11)
    log.begin(20, 3, 5, source="vram", parent=1).idle(20, 1, phase=2).quiet(30, 31).move(32, 2, 30)
    session = load(log.quiet(40, 41), tmp_path, stop=45)
    assert session.phases[1, 1].how == "forked"
    assert self_check([session], Rates.measured([session])).valid
    # With chat 1 already out at 20 s, the fork reads its copy and the chat stays out.
    outcome = replayed(session, 5, 60, 5, 0).outcome
    assert [move.key for move in outcome.moves] == [(1, 1)]
    assert len(outcome.restores) == 1


def test_fork_must_keep_its_parents_idle_tick(tmp_path) -> None:
    log = Log().begin(0, 1, 20).begin(0, 2, 10).idle(1, 1).idle(2, 2).quiet(10, 11)
    log.begin(20, 3, 5, source="vram", parent=1).idle(20, 1, phase=2)
    log.lines[-1].update(idle_tick=3)
    with pytest.raises(LogError, match="a fork changed the idle tick"):
        read_log(log.quiet(30, 31).write(tmp_path / "idle.jsonl"), [])


def test_fork_of_a_chat_outside_vram(tmp_path) -> None:
    log = two_chats().move(31, 1, 30).begin(35, 3, 5, source="ram", parent=1).quiet(40, 41)
    session = load(log, tmp_path, stop=45)
    for outcome in (recorded_outcome(session), replayed(session, 30, 60, 15, 0).outcome):
        assert [(r.ending, r.wait_ms) for r in outcome.restores] == [("text", 2.5)]
        assert outcome.moves[0].returned_after_ms is None
    # Still in VRAM with a longer time, the parent is read there.
    assert replayed(session, 100, 100, 15, 0).outcome.restores == []


def test_fork_that_needs_its_parents_lane(tmp_path) -> None:
    log = Log(lanes=1).begin(0, 1, 20).idle(1, 1).move(5, 1, 4, reason="lane")
    log.begin(5.02, 2, 20, source="ram", parent=1)
    session = load(log, tmp_path, stop=10)
    assert self_check([session], Rates.measured([session])).valid
    for outcome in (recorded_outcome(session), replayed(session, 30, 60, 15, 0).outcome):
        assert len(outcome.moves) == len(outcome.restores) == 1


def test_new_chat_takes_over_an_idle_chats_lane(tmp_path) -> None:
    log = Log().begin(0, 1, 20).begin(0, 2, 10).idle(1, 1).idle(2, 2)
    # Chat 2 leaves although a lane and pages are free and chat 1 comes first in the order.
    log.move(5, 2, 3, reason="lane").begin(5.01, 3, 20, source="vram", replaces=2)
    session = load(log, tmp_path, stop=10)
    check = self_check([session], Rates.measured([session]))
    assert check.valid and check.counts(False) == (1, 1)
    # With a shorter time chat 1 is out before; chat 2, the newest, stays until it is taken over.
    moves = replayed(session, 3, 3, 3, 0).outcome.moves
    assert [(m.key[0], m.reason) for m in moves] == [(1, "normal"), (2, "lane")]

    log.lines[-2]["replaces"] = 1  # the last line is the stop
    with pytest.raises(LogError, match="has not left it"):
        load(log, tmp_path)


def test_taking_over_a_chat_that_already_left_reads_its_copy(tmp_path) -> None:
    log = two_chats().move(35, 1, 34, reason="lane")
    log.begin(35.02, 3, 20, source="vram", replaces=1).quiet(40, 41)
    rates = Rates(copy={"ram": 1e-3}, restore={"ram": 0.5e-3})
    session = load(log, tmp_path, stop=45)
    outcome = Replay(session, Settings(30, 60, 15, 0), rates).run()
    assert [(m.key[0], m.reason) for m in outcome.moves] == [(1, "normal")]
    assert [r.wait_ms for r in outcome.restores] == [pytest.approx(10)]


@pytest.mark.parametrize("reused", [640, 1280])  # chat 1 holds 1280 tokens
def test_ordinary_second_use_takes_over_a_chat_kept_longer(tmp_path, reused) -> None:
    log = two_chats().move(31, 1, 30)
    log.begin(35, 3, 20, source="ram", parent=1, disposable=False, reused_tokens=reused)
    session = load(log.quiet(40, 41), tmp_path, stop=45)
    outcome = replayed(session, 100, 100, 15, 0).outcome
    assert any("shorter copy" in what for what in outcome.gaps) == (reused < 1280)
    assert [(m.key[0], m.reason, m.decided) for m in outcome.moves] == [(1, "lane", 35_000)]
    assert outcome.restores == []


def test_shared_system_prompt_belongs_to_no_chat(tmp_path) -> None:
    """Chats 3 and 4 read the system prompt that chat 1 also began with, from RAM."""
    log = two_chats().begin(30.5, 3, 20, reused_tokens=640).move(31, 1, 30).quiet(40, 41)
    log.begin(45, 4, 20, reused_tokens=640).begin(50, 1, 20, phase=1, source="ram")
    session = load(log, tmp_path, stop=55)
    assert self_check([session], Rates.measured([session])).valid
    assert session.phases[1, 1].how == "returned"
    for outcome in (recorded_outcome(session), replayed(session, 30, 60, 15, 0).outcome):
        assert [m.returned_after_ms for m in outcome.moves] == [19_000]
        assert len(outcome.restores) == 1


@pytest.mark.parametrize("disposable", [False, True])
@pytest.mark.parametrize("source", ["ram", "ssd"])
def test_copy_read_while_its_chat_is_idle_in_vram(tmp_path, source, disposable) -> None:
    """After an edit chat 3 reads an older copy of chat 1, which leaves at its own time."""
    log = two_chats().begin(30.5, 3, 20, source=source, parent=1, disposable=disposable)
    session = load(log.move(31, 1, 30).quiet(40, 41), tmp_path, stop=45)
    check = self_check([session], Rates.measured([session]))
    assert check.valid and check.counts(True) == (1, 1)
    assert session.phases[1, 1].how == "open"
    for settings in ((30, 60, 15, 0), (5, 60, 5, 0), (100, 100, 15, 0)):
        outcome = replayed(session, *settings).outcome
        assert outcome.restores == []
        assert [m.decided for m in outcome.moves] == [1000 + 1000 * settings[0]] * (
            settings[0] < 40
        )


def test_copy_read_while_its_chat_runs(tmp_path) -> None:
    log = Log().begin(0, 1, 20).idle(1, 1).begin(2, 1, 20, phase=1, source="vram")
    session = load(log.begin(3, 2, 20, source="ram", parent=1), tmp_path, stop=5)
    assert recorded_outcome(session).restores == replayed(session, 30, 60, 15, 0).outcome.restores


def test_own_copy_is_not_read_while_the_chat_is_in_vram(tmp_path) -> None:
    log = two_chats().begin(35, 1, 20, phase=1, source="ram")
    with pytest.raises(LogError, match="contradicts where"):
        load(log, tmp_path)


@pytest.mark.parametrize("reason", ["lane", "normal"])
def test_request_overtakes_a_timed_move(tmp_path, capsys, reason) -> None:
    """Chat 1 is due at 31 s; the request that needs its lane arrives during the copy."""
    log = Log(lanes=2).begin(0, 1, 20).begin(0, 2, 10).idle(1, 1).idle(2, 2).quiet(10, 31)
    log.move(31, 1, 30, reason=reason).begin(31.02, 3, 20)
    path = log.write(tmp_path / "idle.jsonl", stop=35)
    check = self_check(read_log(path, []), Rates({}, {}))
    assert check.valid and len(check.matched) + len(check.mixed) == 1
    assert check.time_rule_confirmed == (reason == "normal")
    assert main(["replay", str(path)]) == 0
    assert ("TIME RULE NOT CONFIRMED" in capsys.readouterr().out) == (reason == "lane")


def test_few_mixed_pairs_beside_many_timed_moves_confirm_the_rule(tmp_path) -> None:
    session = load(two_chats().move(31, 1, 30).quiet(40, 41), tmp_path, stop=45)
    check = self_check([session], Rates.measured([session]))
    timed = check.matched[0]
    check.matched, check.mixed = [timed] * 100, [timed] * 5
    assert check.time_rule_confirmed
    check.mixed.append(timed)
    assert check.valid and not check.time_rule_confirmed


def test_request_before_the_idle_time_is_no_timed_move(tmp_path) -> None:
    log = Log(lanes=2).begin(0, 1, 20).begin(0, 2, 10).idle(1, 1).idle(2, 2).quiet(10, 21)
    log.move(29, 1, 28, reason="lane").begin(29.02, 3, 20)
    session = load(log, tmp_path, stop=35)
    (forced,) = recorded_outcome(session).moves
    assert same_decision(forced, replace(forced, reason="normal"))
    assert not same_decision(forced, replace(forced, reason="normal", decided=31_000))


def test_chat_without_a_state_can_end_and_be_forgotten(tmp_path) -> None:
    log = Log().begin(0, 1, 20).idle(1, 1, pages=0, ending="cancelled")
    log.add("forget", 1, chat=1, phase=1, since_idle_ms=0)
    assert [line["type"] for line in log.lines[-3:]] == ["idle", "ending", "forget"]
    assert load(log, tmp_path, stop=2).phases == {}


def test_queued_requests_are_named(tmp_path, capsys) -> None:
    log = Log().begin(5, 1, 20, arrived_ms=1_000)
    assert main(["report", str(log.write(tmp_path / "idle.jsonl", stop=6))]) == 0
    assert "1 requests began more than 1 s after their arrival" in capsys.readouterr().out


def test_forgotten_chat_is_not_guessed(tmp_path) -> None:
    log = two_chats().move(31, 1, 30).quiet(40, 51)
    log.add("forget", 55, chat=1, phase=1, since_idle_ms=54_000)
    session = load(log, tmp_path, stop=60)
    outcome = replayed(session, 200, 200, 15, 0).outcome
    assert outcome.gaps["kept in VRAM past the point where the server forgot it"] == 1


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda lines: lines.pop(4), "records are missing before number 5"),
        (lambda lines: lines.insert(4, {"type": "drops", "count": 3}), "dropped 3 records"),
        (lambda lines: lines[4].pop("saved"), "idle without saved"),
        (lambda lines: lines[4].update(pages=19), "free pages do not match"),
        (lambda lines: lines[4].update(phase=2), "not consecutive"),
        (lambda lines: lines[6].update(t_ms=99_000), "97 s without a record"),
        (lambda lines: lines[6].update(t_ms=500), "runs backwards"),
        (lambda lines: lines[0].update(version=1), "version 1 is not supported"),
        (lambda lines: lines[2].update(lines[1] | {"seq": 2}), "one settings record"),
        (lambda lines: lines[4].update(saved="other"), "unknown saved 'other'"),
        (lambda lines: lines[5].update(chat=1, phase=2, idle_tick=1), "free pages do not match"),
        # Chat 2 began beside chat 1 and went idle after it: the order of the starts is refused.
        (
            lambda lines: lines[5].update(idle_tick=1),
            "idle tick of a chat that ran is not the newest",
        ),
    ],
)
def test_damaged_logs_are_refused(tmp_path, capsys, damage, message) -> None:
    log = moved_at_30_back_at_50()
    damage(log.lines)
    path = log.write(tmp_path / "idle.jsonl")
    with pytest.raises(LogError, match=message):
        read_log(path, [])
    assert main(["report", str(path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and message in captured.err


def test_torn_lines(tmp_path) -> None:
    log = moved_at_30_back_at_50()
    path = tmp_path / "idle.jsonl"
    text = "".join(json.dumps(line) + "\n" for line in log.lines)
    path.write_text(text + '{"type":"sta', encoding="utf-8")
    (session,) = read_log(path, [])
    assert not session.stopped
    path.write_text(text + '{"type":"sta\n' + json.dumps(log.lines[-1]) + "\n", encoding="utf-8")
    with pytest.raises(LogError, match="torn line"):
        read_log(path, [])


def test_a_damaged_session_costs_only_itself(tmp_path, capsys) -> None:
    good = two_chats().lines
    path = tmp_path / "idle.jsonl"
    bad = [{"type": "session", "version": 2}, *good[2:]]

    def write(*sessions) -> None:
        lines = [json.dumps(line) + "\n" for session in sessions for line in session]
        path.write_text("".join(lines), encoding="utf-8")

    write(bad, good)
    assert [session.number for session in read_log(path, [])] == [2]
    assert "left out: session 1: line 2: records are missing" in capsys.readouterr().out
    assert [session.number for session in read_log(path, [2])] == [2]
    assert capsys.readouterr().out == ""
    with pytest.raises(LogError, match="session 1: line 2"):
        read_log(path, [1, 2])
    with pytest.raises(LogError, match="2 sessions"):
        read_log(path, [3])
    write(bad, bad)
    with pytest.raises(LogError, match=r"session 1: .*; session 2: "):
        read_log(path, [])


def test_invalid_replay_shows_no_result(tmp_path, capsys) -> None:
    path = moved_at_30_back_at_50().write(tmp_path / "idle.jsonl", stop=70)
    assert main(["replay", str(path), "--normal", "60"]) == 1
    out = capsys.readouterr().out
    assert "NOT VALID" in out and "replay only: session 1, chat 2 phase 1" in out
    assert "tokens held" not in out


def test_commands(tmp_path, capsys) -> None:
    log = two_chats().move(31, 1, 30).quiet(40, 41).begin(50, 1, 20, phase=1, source="ram")
    path = log.write(tmp_path / "idle.jsonl", stop=60)
    assert main(["report", str(path)]) == 0
    out = capsys.readouterr().out
    assert "no idle phase follows a reply that ended with tool" in out
    assert main(["replay", str(path), "--normal", "15", "--floor", "641"]) == 0
    out = capsys.readouterr().out
    assert "reproduced 1 of 1 moves by idle time and 0 of 0 moves" in out
    assert "text 15 s, tool 60 s, below the floor 15 s, floor 2 extents" in out
    assert "says nothing about the time below the floor" in out
    assert main(["sweep", str(path), "--normal", "10,20,60", "--floor-timeout", "15"]) == 0
    out = capsys.readouterr().out
    assert "20/60/15, 0" in out and "60/60/15, 0" in out
    assert "1 combinations are not allowed" in out
    assert main(["replay", str(path), "--normal", "10"]) == 2
    assert "exceeds another" in capsys.readouterr().err


def test_each_kind_of_move_must_be_reproduced(tmp_path) -> None:
    check = self_check([load(moved_at_30_back_at_50(), tmp_path)], Rates({}, {}))
    pressure = (1, replace(check.replay_only[0][1], reason="lane"))
    # One wrong move by idle time stays visible beside any number of right moves for requests.
    check.matched += [pressure] * 1000
    assert check.counts(False) == (1000, 1000) and not check.valid


def test_pages_freed_early_complete_an_extent(tmp_path) -> None:
    """The replay acts a moment before the server and must not then move a second chat."""
    log = Log(floor_extents=6)
    log.demand = 0
    for chat, start in ((1, 0), (2, 1), (3, 2)):
        log.begin(start, chat, 8).idle(start, chat)
    log.quiet(10, 41).begin(41, 4, 20)  # 56 free pages: one extent short of the floor
    log.move(41.02, 1, 41.02, reason="floor").quiet(50, 61)
    session = load(log, tmp_path)
    check = self_check([session], Rates.measured([session]))
    assert check.valid and check.counts(True) == (1, 1)
