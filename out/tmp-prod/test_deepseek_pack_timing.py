import contextlib
import json
import math

import deepseek_pack_timing as timing
import pytest
from test_deepseek_balance_gate import timing_lines
from test_deepseek_pack_gate import config

WIDTHS = timing.WIDTHS


@pytest.fixture(autouse=True)
def restore_gates(monkeypatch):
    for module, names in (
        (timing.balance, ("PARTS", "NAME", "ENTRY", "ROOT")),
        (timing.cand, ("ROOT", "NAME", "TIMED")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))


def test_the_container_runs_this_script_on_both_sealed_packs(tmp_path):
    argv = timing.launch_argv(config(), tmp_path)
    assert argv[argv.index("--name") + 1] == timing.NAME
    assert "python3 -B /gate/deepseek_pack_timing.py --worker" in argv[-4]
    assert argv[-2:] == [str(60 * timing.CAP), f"--only={timing.PART}"]
    assert f"type=bind,src={tmp_path},dst=/ab" in argv
    for name in ("old", "new"):
        assert any(item.startswith(f"type=bind,src=/packs/{name}/") for item in argv)


def test_it_waits_for_the_gate_the_players_and_the_cards(tmp_path, monkeypatch):
    times, free = [], [True]
    monkeypatch.setattr(timing.pack, "play_intervals", lambda: times)
    monkeypatch.setattr(timing.gate, "locks_free", lambda: free[0])
    (tmp_path / "correct.json").write_text("{}")
    assert timing.wait_reason(tmp_path, 1000) == "waiting for the pack gate's speed"
    (tmp_path / "speed.json").write_text("{}")
    assert timing.wait_reason(tmp_path, 1000) is None
    times.append([1000 + 60 * timing.ESTIMATE - 1, math.inf])
    assert "people play" in timing.wait_reason(tmp_path, 1000)
    times[0] = [0, 999]
    free[0] = False
    assert "locks" in timing.wait_reason(tmp_path, 1000)


def test_an_arm_is_timed_with_its_sealed_command(tmp_path, monkeypatch):
    waves = []

    @contextlib.contextmanager
    def server(directory, served, split, _deadline, timing):
        directory.mkdir()
        assert (split, timing) == ("layer-balanced", True)
        assert "--expert-pair-split" not in served["argv"]
        yield "log", 0, {"map": split}
        lines = [timing_lines(99).replace("rows=4", f"rows={c}") for c in WIDTHS]
        (directory / "server.log").write_text("\n".join(lines))

    monkeypatch.setattr(timing.balance, "server", server)
    monkeypatch.setattr(timing.gate, "wave", lambda panel, c, *_: waves.append((panel, c)) or [0])
    monkeypatch.setattr(timing.gate, "records", lambda *_: (0, []))
    result = timing.measure(tmp_path / "new", config(), "new")
    assert set(result["widths"]) == {"C1", "C4", "C8"}
    assert waves == [(panel, c) for c in WIDTHS for panel in ("code", "prose")]
    json.dumps(result)


@pytest.mark.parametrize("error", [FileExistsError("TIMED-RUN"), RuntimeError("build lock")])
def test_it_waits_again_when_another_run_marks_the_host_first(tmp_path, monkeypatch, error):
    """The errors of the run itself still end it."""
    starts = []

    @contextlib.contextmanager
    def timed_run(_parts):
        starts.append(1)
        if len(starts) == 1:
            raise error
        yield

    def launch(*_):
        raise RuntimeError("the run itself")

    for name in ("inputs", "correct", "speed"):
        (tmp_path / f"{name}.json").write_text("{}")
    monkeypatch.setattr(timing.cand, "timed_run", timed_run)
    monkeypatch.setattr(timing.cand, "TIMED_RUN", tmp_path / "TIMED-RUN")
    monkeypatch.setattr(timing.pack, "play_intervals", list)
    monkeypatch.setattr(timing, "launch_argv", launch)
    monkeypatch.setattr(timing.time, "sleep", lambda _: None)
    for name in ("locks_free", "check_production", "check_memory"):
        monkeypatch.setattr(timing.gate, name, lambda: True)
    with pytest.raises(RuntimeError, match="the run itself"):
        timing.execute(tmp_path, config(), None)
    assert len(starts) == 2
