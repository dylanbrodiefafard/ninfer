import json
import os
import signal
import subprocess
import sys
import time
from textwrap import dedent
from threading import Event
from types import SimpleNamespace

import pytest
import stage1
import stage1_priority
import stage1_progress
from scan_jobs import unique_scan_jobs


@pytest.fixture
def supervisor(tmp_path, monkeypatch, request):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        handler = signal.getsignal(sig)
        request.addfinalizer(lambda sig=sig, handler=handler: signal.signal(sig, handler))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(stage1, "check_ram", lambda _: None)
    monkeypatch.setattr(stage1.Supervisor, "POLL_SECONDS", 0.05)
    return stage1.Supervisor(work, 3, estimate=10, stall=0.6)


def test_silent_child_tree_survives_while_doing_disk_io(supervisor, tmp_path, monkeypatch):
    real_processes = stage1_progress.processes
    # Observe real kernel disk counters exclusively; the workload logs nothing and writes
    # outside the watched output directories. The session leader only waits for its child.
    monkeypatch.setattr(
        stage1_progress,
        "processes",
        lambda *args: ((key, (0, disk)) for key, (_, disk) in real_processes(*args)),
    )
    worker = dedent("""\
        import os, sys, time
        with open(sys.argv[1], 'wb', buffering=0) as out:
            for _ in range(12):
                out.write(bytes(4096))
                os.fsync(out.fileno())
                time.sleep(0.1)
        """)
    path = tmp_path / "payload"
    supervisor.run(
        [
            sys.executable,
            "-c",
            "import subprocess, sys; subprocess.run(sys.argv[1:], check=True)",
            sys.executable,
            "-c",
            worker,
            path,
        ],
        [],
    )
    assert path.stat().st_size == 12 * 4096


def test_stuck_child_is_killed(supervisor, tmp_path):
    path = tmp_path / "pid"
    worker = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(60)"
    with pytest.raises(RuntimeError, match="workload stalled"):
        supervisor.run([sys.executable, "-c", worker, path], [])
    with pytest.raises(ProcessLookupError):
        os.kill(int(path.read_text()), 0)


def test_progress_cannot_extend_block_deadline(supervisor):
    worker = "while True: pass"
    with pytest.raises(RuntimeError, match="block time cap reached"):
        supervisor.run([sys.executable, "-c", worker], [], cap=0.3)


def test_block_deadline_does_not_wait_for_hanging_gpu_probes(supervisor, monkeypatch):
    release = Event()
    probes = {name: Event() for name in ("nvidia-smi", "rocm-smi")}
    timeouts = {}

    def hang(command, *, timeout, **_kwargs):
        name = command[0]
        timeouts[name] = timeout
        probes[name].set()
        release.wait(3)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(stage1_progress.sp, "check_output", hang)
    monkeypatch.setattr(stage1_priority, "gpu_command", lambda command: command)
    monkeypatch.setattr(stage1_progress, "processes", lambda *_: ())
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="block time cap reached"):
            supervisor.run(
                [sys.executable, "-c", "import time; time.sleep(60)"], [], gpu=True, cap=0.3
            )
        assert time.monotonic() - started < 2
        assert all(probe.is_set() for probe in probes.values())
        assert timeouts == dict.fromkeys(probes, stage1_progress.PROBE_TIMEOUT)
    finally:
        release.set()


def test_timed_out_gpu_probe_is_not_evidence(monkeypatch):
    def timed_out(command, *, timeout, **_kwargs):
        raise subprocess.TimeoutExpired(command, timeout, output=b"100\n")

    monkeypatch.setattr(stage1_progress.sp, "check_output", timed_out)
    assert not stage1_progress.nvidia_active("test-uuid")
    assert not stage1_progress.amd_active(stage1.PCIS)


@pytest.mark.parametrize(("allowed", "attempts"), [(-2, [-5, -2]), (-1, [-5, -2, -1])])
def test_nice_falls_back_from_soft_rlimit(monkeypatch, capsys, allowed, attempts):
    calls = []

    def set_priority(which, who, value):
        calls.append((which, who, value))
        if value < allowed:
            raise PermissionError

    monkeypatch.setattr(os, "setpriority", set_priority)
    monkeypatch.setattr(os, "getpriority", lambda *_: 19)
    monkeypatch.setattr(stage1_priority.resource, "getrlimit", lambda _: (22, 25))
    stage1_priority.set_gpu_nice()
    assert calls == [(os.PRIO_PROCESS, 0, value) for value in attempts]
    assert f"using nice {allowed}" in capsys.readouterr().err


def test_inherited_nice_19_without_allowance_still_executes_worker():
    result = subprocess.run(
        [
            "chrt",
            "--idle",
            "0",
            "nice",
            "-n",
            "19",
            "prlimit",
            "--nice=0:0",
            *stage1_priority.gpu_command(
                [sys.executable, "-c", "import os; print(os.getpriority(os.PRIO_PROCESS, 0))"]
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "19"
    assert "Warning: GPU nice -5 refused; using inherited nice 19" in result.stderr


@pytest.mark.parametrize(
    ("samples", "completes", "status", "reason", "timeouts"),
    [
        pytest.param(
            ("timeout",) * 4, True, 1, "no valid calibration safety sample", 4, id="no-sample"
        ),
        pytest.param(
            ("timeout",) * 4, False, 124, "workload stalled: no progress for 1s", 4, id="stall"
        ),
        pytest.param(("valid", "timeout", "valid"), True, 0, "workload exited", 1, id="recovered"),
        pytest.param(
            ("valid", "timeout"),
            True,
            1,
            "calibration safety sample timed out without recovery",
            1,
            id="unrecovered-at-exit",
        ),
        pytest.param(
            ("valid",), False, 1, "calibration safety sampling deadline exceeded", 1, id="hung"
        ),
    ],
)
def test_calibration_requires_safety_samples(
    supervisor, tmp_path, monkeypatch, samples, completes, status, reason, timeouts
):
    from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

    sampled = tmp_path / "sampled"
    pid = tmp_path / "pid"
    output = tmp_path / "worker-output"
    worker = dedent("""\
        import os, sys, time
        from pathlib import Path
        if '--print-peak-ram-bytes' in sys.argv:
            print(0)
            sys.exit(0)
        sampled, pid, output = map(Path, sys.argv[1:4])
        pid.write_text(str(os.getpid()))
        while not sampled.exists() or sys.argv[4] == 'stall':
            time.sleep(0.01)
        output.write_text('complete')
        """)
    args = SimpleNamespace(out=tmp_path)
    command = [sys.executable, "-c", worker, sampled, pid, output, "exit" if completes else "stall"]
    monkeypatch.setitem(
        sys.modules,
        "collect_1214_code",
        SimpleNamespace(prepare=lambda *_a, **_kw: (tmp_path, command)),
    )
    monkeypatch.setattr(stage1_priority, "gpu_command", lambda command: command)
    monkeypatch.setattr(stage1, "check_idle", lambda *_a, **_kw: None)
    monkeypatch.setattr(stage1_progress, "processes", lambda *_: ())
    monkeypatch.setattr(stage1_progress.Progress, "gpu_active", lambda _: False)
    monkeypatch.setattr(watch, "POLL_SECONDS", 0.05)
    supervisor.stall = 1
    if samples == ("valid",):
        monkeypatch.setattr(stage1_progress, "PROBE_TIMEOUT", 0.2)
    attempts = iter(samples)
    release = Event()

    def gpu_sample(_uuid, timeout):
        attempt = next(attempts, None)
        if attempt == "valid":
            return 42, 100, set()
        if attempt is None:
            # The monitor has consumed the scripted samples before starting this probe.
            sampled.touch()
            release.wait(3)
        raise subprocess.TimeoutExpired("nvidia-smi", timeout)

    monkeypatch.setattr(watch, "gpu_sample", gpu_sample)
    monkeypatch.setattr(watch, "available_kib", lambda: 64 * watch.GIB_KIB)
    receipt = tmp_path / "watchdog.json"
    run = supervisor.run
    seals = []

    def run_or_seal(command, fds, **kwargs):
        if "--seal-only" not in command:
            return run(command, fds, **kwargs)
        assert output.read_text() == "complete"
        seals.append(json.loads(receipt.read_text()))

    monkeypatch.setattr(supervisor, "run", run_or_seal)
    try:
        if status == 0:
            supervisor.calibration(args, [])
        else:
            with pytest.raises(RuntimeError, match=reason):
                supervisor.calibration(args, [])
        report = json.loads(receipt.read_text())
        expected = dict(exit_status=status, reason=reason, probe_timeouts=timeouts)
        if "valid" in samples:
            assert expected.items() <= report.items()
            assert report["peak_gpu_used_mib"] == 42
        else:
            assert report == expected
        assert seals == ([report] if status == 0 else [])
        assert output.exists() == completes
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)
    finally:
        release.set()


@pytest.mark.parametrize("job", [["routed", 6], ["engram", 1, 0, 4096]])
def test_scan_jobs_merge_repeats_but_reject_different_measurements(tmp_path, job):
    scan, rerun = tmp_path / "scan.jsonl", tmp_path / "rerun.jsonl"
    row = dict(job=job, stats=[1, 2, 3], secs=0.5)
    scan.write_text(json.dumps(row) + "\n")
    rerun.write_text(json.dumps(dict(row, secs=1.0)) + "\n")
    assert list(unique_scan_jobs([scan, rerun])) == [row]
    rerun.write_text(json.dumps(dict(row, stats=[2, 2, 3])) + "\n")
    with pytest.raises(ValueError, match="conflicting repeated scan job"):
        list(unique_scan_jobs([scan, rerun]))
