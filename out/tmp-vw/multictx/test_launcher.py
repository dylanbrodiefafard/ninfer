"""CPU-only launcher checks; Docker is stubbed and all inputs are synthetic."""

import fcntl
import json
import os
import runpy
import signal
import sys
import time
from pathlib import Path

import common as c
import pytest
import run_arm as launcher

HERE = Path(__file__).resolve().parent
CONTAINER_ID = "f" * 64
NAME = "multictx-stub"


@pytest.mark.parametrize(
    ("scenario", "status", "destructive"),
    [
        ("conflict", 5, []),
        ("reused", 0, []),
        ("renamed", 9, []),
        ("offline", 9, []),
        ("normal", 0, ["stop", "rm"]),
        ("stuck", 124, ["stop", "rm"]),
        ("signal", 143, ["stop", "rm"]),
        ("stop-hung", 0, ["stop", "rm"]),
        ("create-hung", 5, ["stop", "rm"]),
        ("create-unrecorded", 9, []),
    ],
)
def test_arm_teardown_and_locks(tmp_path, monkeypatch, scenario, status, destructive):
    cid = tmp_path / "cid"
    locks = [tmp_path / "queue.lock", tmp_path / "device.lock"]
    command = tmp_path / "command.json"
    command.write_text(json.dumps(["docker", "create", str(cid)]))
    stub = tmp_path / "docker"
    stub.write_text(
        f"#!{sys.executable}\n"
        f"""
import json
import os
import sys
import time
from pathlib import Path

root = Path(__file__).parent
state = root / 'state'
scenario = {scenario!r}
identity = {CONTAINER_ID!r}
name = {NAME!r}
action, *args = sys.argv[1:]
with (root / 'calls.jsonl').open('a') as log:
    print(json.dumps(sys.argv[1:]), file=log)

if action == 'create':
    if scenario == 'conflict':
        sys.exit(1)
    if scenario == 'create-unrecorded':
        time.sleep(8)
    Path(args[0]).write_bytes(identity.encode())
    state.write_text(name)
    if scenario == 'create-hung':
        time.sleep(8)
elif action == 'ps':
    assert f'id={{identity}}' in args
    if state.exists():
        found = state.read_text()
        if found == 'offline':
            sys.exit(1)
        if found != 'foreign':
            print(identity, found)
elif action == 'start':
    assert args == ['--attach', identity]
    (root / 'client-pid').write_text(str(os.getpid()))
    if scenario in ('stuck', 'signal'):
        time.sleep(8)
    outcome = {{'reused': 'foreign', 'renamed': 'other-name', 'offline': 'offline'}}
    state.write_text(outcome.get(scenario, name))
elif action == 'stop':
    if scenario == 'stop-hung':
        time.sleep(8)
elif action == 'rm':
    state.unlink()
else:
    sys.exit(88)
"""
    )
    stub.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(launcher, "ARM_SECONDS", 1)
    monkeypatch.setattr(launcher, "POLL_SECONDS", 0.02)
    arm = launcher.Arm()
    monkeypatch.setattr(arm, "admission", lambda: None)
    capture = launcher.capture
    args = ["screen", "stub", "decomp", "--superset", "pack", "--", "--contexts", "ctx"]

    def arm_capture(argv, seconds):
        if argv[1] == HERE / "cmd.py":
            assert argv[2:] == ["--write", *args]
            return 0, json.dumps([str(command), str(cid), NAME])
        if argv[1] in ("create", "stop"):
            seconds = 1
        return capture(argv, seconds)

    def available_gib():
        if scenario == "signal" and (tmp_path / "client-pid").exists():
            os.kill(os.getpid(), signal.SIGTERM)
        return 25

    monkeypatch.setattr(launcher, "capture", arm_capture)
    monkeypatch.setattr(launcher, "available_gib", available_gib)
    previous = signal.signal(signal.SIGTERM, arm.on_signal)
    before = time.monotonic()
    try:
        if status:
            with pytest.raises(launcher.ArmExit) as error:
                arm.run(args, locks=locks)
            assert error.value.status == status
        else:
            assert arm.run(args, locks=locks) == 0
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert time.monotonic() - before < 5
    calls = list(map(json.loads, (tmp_path / "calls.jsonl").read_text().splitlines()))
    changes = [args for args in calls if args[0] in ("stop", "kill", "rm")]
    assert [args[0] for args in changes] == destructive
    assert all(args[-1] == CONTAINER_ID for args in changes)
    if scenario == "reused":
        assert (tmp_path / "state").read_text() == "foreign"
    if scenario in ("stuck", "signal"):
        pid = int((tmp_path / "client-pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    for path in locks:
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_cmd_requires_and_mounts_explicit_superset(tmp_path, monkeypatch, capsys):
    root = tmp_path / "screen"
    root.mkdir()
    superset = tmp_path / "campaign.ninfer"
    superset.touch()
    monkeypatch.setattr(c, "PRIVATE", tmp_path)
    monkeypatch.syspath_prepend(str(HERE.parent))
    import max_profile as mp

    image_id = "sha256:" + "e" * 64
    monkeypatch.setattr(mp, "runner_image", lambda _args: image_id)
    command = HERE / "cmd.py"
    argv = [str(command), str(root), "test-arm", "decomp", "--cpu-check"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(command), run_name="__main__")
    assert error.value.code == 2
    assert "--superset" in capsys.readouterr().err
    assert not (root / "work").exists()

    monkeypatch.setattr(sys, "argv", [*argv, "--superset", str(superset)])
    runpy.run_path(str(command), run_name="__main__")
    cmd = json.loads(capsys.readouterr().out)
    assert [arg for arg in cmd if arg.endswith(":/input/superset.ninfer:ro")] == [
        f"{superset}:/input/superset.ninfer:ro"
    ]
    assert f"{root / 'work'}:/qualification:rw" in cmd
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert image_id in cmd and "--device" not in cmd
    assert cmd[-1] == "--check"

    monkeypatch.setattr(sys, "argv", [*sys.argv, "--write"])
    runpy.run_path(str(command), run_name="__main__")
    path, cid, name = json.loads(capsys.readouterr().out)
    create = json.loads(Path(path).read_bytes())
    assert name == "multictx-test-arm"
    assert create == ["docker", "create", f"--cidfile={cid}", *cmd[3:]]
    assert not Path(cid).exists()
