import contextlib
import json
import math

import deepseek_pack_timing as timing
import pytest
from test_deepseek_balance_gate import timing_lines
from test_deepseek_pack_gate import config


@pytest.fixture(autouse=True)
def restore_gates(monkeypatch):
    for module, names in ((timing.balance, ("PARTS", "NAME", "ENTRY", "ROOT")),):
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


@pytest.mark.parametrize("lists_rounds", [True, False])
def test_an_arm_falls_back_to_the_times_alone(tmp_path, monkeypatch, lists_rounds):
    started, waves = [], []

    @contextlib.contextmanager
    def workload(_argv, _log, env):
        yield started.append(env["NINFER_DEEPSEEK_ROUND_TIMING"])

    @contextlib.contextmanager
    def server(directory, served, split, _deadline, timing):
        directory.mkdir()
        assert (split, timing) == ("layer-balanced", True)
        assert "--expert-pair-split" not in served["argv"]
        with timing_module.gate.workload([], None, env={"NINFER_DEEPSEEK_ROUND_TIMING": "0"}):
            if started[-1] == "attribution" and not lists_rounds:
                raise RuntimeError("server exited")
            yield "log", 0, {"map": split}
        lines = "\n".join(
            timing_lines(99).replace("rows=4", f"rows={c}") for c in timing_module.WIDTHS
        )
        listed = "round-attribution 1 3\n" * (started[-1] == "attribution")
        (directory / "server.log").write_text(f"{lines}\n{listed}")

    timing_module = timing
    monkeypatch.setattr(timing.gate, "workload", workload)
    monkeypatch.setattr(timing.balance, "server", server)
    monkeypatch.setattr(timing.gate, "wave", lambda panel, c, *_: waves.append((panel, c)) or [0])
    monkeypatch.setattr(timing.gate, "records", lambda *_: (0, []))
    monkeypatch.setattr(timing.pack, "settle", lambda: None)
    result = timing.measure_arm(tmp_path, config(), "new")
    assert started == ["attribution"] if lists_rounds else ["attribution", "0"]
    assert result["listed_rounds"] == int(lists_rounds)
    assert set(result["widths"]) == {"C1", "C4", "C8"}
    assert waves[-1] == ("prose", 8)
    assert timing.gate.workload is workload
    json.dumps(result)
