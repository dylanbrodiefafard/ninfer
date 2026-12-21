"""CPU-only launcher checks; Docker is stubbed and all inputs are synthetic."""

import fcntl
import json
import os
import runpy
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import UnixStreamServer
from threading import Thread
from urllib.parse import unquote

import common as c
import pytest
import run_arm as launcher

HERE = Path(__file__).resolve().parent
CONTAINER_ID = "f" * 64
NAME = "multictx-stub"
OWNER = "org.ninfer.multictx.launch=" + "a" * 32


@pytest.mark.parametrize(
    ("scenario", "status", "destructive"),
    [
        ("conflict", 9, []),
        ("reused", 0, []),
        ("renamed", 0, ["stop", "rm"]),
        ("foreign-at-stop", 0, ["stop", "rm"]),
        ("foreign-at-rm", 0, ["stop", "rm"]),
        ("unverified-engine", 5, []),
        ("offline", 9, []),
        ("normal", 0, ["stop", "rm"]),
        ("worker-failed", 42, ["stop", "rm"]),
        ("stuck", 124, ["stop", "rm"]),
        ("signal", 143, ["stop", "rm"]),
        ("stop-hung", 0, ["stop", "rm"]),
        ("create-hung", 5, ["rm"]),
        ("create-unobserved", 9, []),
        ("create-failed", 5, ["rm"]),
        ("create-late", 5, ["rm"]),
        ("create-after-sweep", 9, []),
        ("create-multiple", 5, ["rm", "rm"]),
        ("create-failed-offline", 9, []),
        ("create-failed-removal", 9, ["rm"] * 5),
    ],
)
def test_arm_teardown_and_locks(tmp_path, monkeypatch, scenario, status, destructive):
    locks = [tmp_path / "queue.lock", tmp_path / "device.lock"]
    command = tmp_path / "command.json"
    command.write_text(json.dumps(["docker", "create", "--label", OWNER, "--name", NAME]))
    stub = tmp_path / "docker"
    stub.write_text(
        f"#!{sys.executable}\n"
        f"""
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).parent
state = root / 'state'
scenario = {scenario!r}
identity = {CONTAINER_ID!r}
name = {NAME!r}
owner = {OWNER!r}
other_id = 'e' * 64
if Path(sys.argv[0]).name == 'docker':
    host, socket, action, *args = sys.argv[1:]
    assert (host, socket) == ('--host', 'unix:///var/run/docker.sock')
else:
    assert sys.argv[1:4] == ['--disable', '--unix-socket', '/var/run/docker.sock']
    method, url = sys.argv[-2:]
    path = urlsplit(url).path
    if path == '/version':
        action, args = 'version', []
    else:
        _, version, containers, selector, *operation = path.split('/')
        assert (version, containers) == ('v1.52', 'containers')
        action = 'rm' if method == 'DELETE' else operation[0]
        args = [selector]
with (root / 'calls.jsonl').open('a') as log:
    print(json.dumps([action, *args]), file=log)

if action == 'version':
    print(json.dumps({{'Version': '99.0.0' if scenario == 'unverified-engine' else '29.1.3'}}))
elif action == 'create':
    assert args == ['--label', owner, '--name', name]
    if scenario == 'conflict':
        state.write_text('foreign')
        sys.exit(1)
    if scenario == 'create-unobserved':
        time.sleep(8)
    if scenario in ('create-late', 'create-after-sweep'):
        (root / 'pending').write_text('1' if scenario == 'create-late' else '6')
        sys.exit(1)
    state.write_text('offline' if scenario == 'create-failed-offline' else name)
    if scenario == 'create-multiple':
        (root / 'extra').touch()
        sys.exit(1)
    if scenario == 'create-hung':
        time.sleep(8)
    if scenario.startswith('create-failed'):
        sys.exit(1)
    print(identity)
elif action == 'ps':
    assert args == ['-a', '--no-trunc', '--filter', f'label={{owner}}', '--format', '{{{{.ID}}}}']
    pending = root / 'pending'
    if pending.exists():
        left = int(pending.read_text())
        if left == 0:
            pending.unlink()
            state.write_text(name)
        else:
            pending.write_text(str(left - 1))
    if state.exists():
        found = state.read_text()
        if found == 'offline':
            sys.exit(1)
        if found not in ('foreign', 'foreign-full-id-name'):
            print(identity)
    if (root / 'extra').exists():
        print(other_id)
elif action in ('start', 'wait', 'stop', 'rm'):
    if scenario == f'foreign-at-{{action}}':
        state.write_text('foreign-full-id-name')
    target = unquote(args[0])
    # Moby checks the NUL-terminated ID index only after trying the literal name.
    if state.exists() and state.read_text() == 'foreign-full-id-name':
        if target == identity:
            state.write_text('foreign-touched')
        sys.exit(22)
    assert target in (identity + '\\0', other_id + '\\0')
    if action == 'wait':
        (root / 'client-pid').write_text(str(os.getpid()))
        if scenario in ('stuck', 'signal'):
            time.sleep(8)
        outcome = {{'reused': 'foreign', 'renamed': 'other-name', 'offline': 'offline'}}
        state.write_text(outcome.get(scenario, name))
        print(json.dumps({{'StatusCode': 42 if scenario == 'worker-failed' else 0}}))
    elif action == 'stop' and scenario == 'stop-hung':
        time.sleep(8)
    elif action == 'rm':
        if scenario == 'create-failed-removal':
            sys.exit(22)
        (root / 'extra' if target == other_id + '\\0' else state).unlink()
else:
    sys.exit(88)
"""
    )
    stub.chmod(0o700)
    (tmp_path / "curl").symlink_to(stub)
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
            return 0, json.dumps([str(command), OWNER, NAME])
        if argv[3] == "create" or argv[-1].endswith("/stop?t=150"):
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
        if not status or scenario == "worker-failed":
            assert arm.run(args, locks=locks) == status
        else:
            with pytest.raises(launcher.ArmExit) as error:
                arm.run(args, locks=locks)
            assert error.value.status == status
            if status == 9:
                message = str(error.value)
                assert f"name={NAME!r}" in message and f"label={OWNER!r}" in message
                if scenario in ("offline", "create-failed-removal"):
                    assert f"id={CONTAINER_ID}" in message
                if scenario in ("conflict", "create-unobserved", "create-after-sweep"):
                    assert "create may still be in flight" in message
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert time.monotonic() - before < 5
    calls = list(map(json.loads, (tmp_path / "calls.jsonl").read_text().splitlines()))
    changes = [args for args in calls if args[0] in ("stop", "kill", "rm")]
    assert [args[0] for args in changes] == destructive
    assert all(args[-1] in (CONTAINER_ID + "%00", "e" * 64 + "%00") for args in changes)
    if scenario in ("conflict", "reused"):
        assert (tmp_path / "state").read_text() == "foreign"
    if scenario.startswith("foreign-at-"):
        assert (tmp_path / "state").read_text() == "foreign-full-id-name"
    if scenario in ("create-failed", "create-hung", "create-late", "create-multiple"):
        assert not (tmp_path / "state").exists()
        assert not (tmp_path / "extra").exists()
        assert "start" not in {args[0] for args in calls}
    if scenario == "create-late":
        assert [args[0] for args in calls] == ["version", "create", "ps", "ps", "rm", "ps"]
    if scenario == "unverified-engine":
        assert calls == [["version"]]
    if scenario in ("stuck", "signal"):
        pid = int((tmp_path / "client-pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    for path in locks:
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if scenario == "create-after-sweep":
        assert not (tmp_path / "state").exists()
        assert launcher.find_containers(OWNER) == {CONTAINER_ID}


def test_exact_selector_survives_http_transport(tmp_path, monkeypatch):
    requests = []

    class Engine(BaseHTTPRequestHandler):
        def do_DELETE(self):
            selector = unquote(self.path.split("/")[-1].split("?")[0])
            requests.append(selector)
            # The old ID is absent; the foreign name can only match a bare selector.
            self.send_response_only(204 if selector == CONTAINER_ID else 404)
            self.end_headers()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launcher, "DOCKER_SOCKET", "engine.sock")
    with UnixStreamServer("engine.sock", Engine) as engine:
        engine.timeout = 5
        server = Thread(target=engine.handle_request)
        server.start()
        try:
            rc, _ = launcher.capture(launcher.exact_request("DELETE", CONTAINER_ID, "?force=1"), 5)
        finally:
            server.join()
    assert rc == 22  # curl reports the fabricated 404.
    assert requests == [CONTAINER_ID + "\0"]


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
    path, owner, name = json.loads(capsys.readouterr().out)
    create = json.loads(Path(path).read_bytes())
    assert name == "multictx-test-arm"
    assert owner.startswith("org.ninfer.multictx.launch=")
    assert create == ["docker", "create", "--label", owner, *cmd[3:]]
    runpy.run_path(str(command), run_name="__main__")
    next_path, next_owner, next_name = json.loads(capsys.readouterr().out)
    assert next_path != path and next_owner != owner and next_name == name
