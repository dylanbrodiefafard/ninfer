"""C4 native GPU custody and production interlock, adapted from PM6."""

import fcntl
import json
import os
import re
import select
import signal
import socket
import stat
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

from receipts import publish

HERE = Path(__file__).resolve().parent
GPU = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
UNIT_PREFIX = "ninfer-c4exp-"
WORKER_UNIT = re.compile(rf"{UNIT_PREFIX}[0-9a-f]{{32}}\.service")
LOCKS = (
    Path("/tmp/ninfer-gpu-queue.lock"),
    Path("/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock"),
)
LEASE = 180  # No new heartbeat after failure; leave margin inside the four-minute bound.
BOOT = Path("/proc/sys/kernel/random/boot_id")
SLICE = Path(
    f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice"
)
ENV = (
    "PI_WORKER_ROOT",
    "CUDA_CACHE_PATH",
    "HIP_VISIBLE_DEVICES",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTORCH_ALLOC_CONF",
    "ROCR_VISIBLE_DEVICES",
    "TMPDIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCHINDUCTOR_COMPILE_THREADS",
    "TRITON_CACHE_DIR",
    "XDG_CACHE_HOME",
)


class StopRun(Exception):
    pass


def diagnostics(text):
    # A stopped log consumer must not hold up production or lock release.
    with suppress(OSError):
        data = (text + "\n").encode(errors="backslashreplace")
        if stat.S_ISSOCK(os.fstat(2).st_mode):
            with socket.socket(fileno=os.dup(2)) as channel:
                channel.send(data, socket.MSG_DONTWAIT)
        else:
            fd = os.open("/proc/self/fd/2", os.O_WRONLY | os.O_NONBLOCK | os.O_APPEND)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)


@contextmanager
def open_lock(path, flags):
    fd = os.open(path, flags | os.O_CLOEXEC, 0o666)
    try:
        yield fd
    finally:
        os.close(fd)


def take_lock(fd, path, deadline):
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise StopRun(f"busy lock: {path.name}") from None
            time.sleep(min(0.25, remaining))


@contextmanager
def open_gpu_locks(paths):
    # Create absent inodes without truncating existing ones, before taking either flock.
    with ExitStack() as stack:
        yield [stack.enter_context(open_lock(path, os.O_RDWR | os.O_CREAT)) for path in paths]


@contextmanager
def locks(paths, deadline):
    with open_gpu_locks(paths) as fds:
        for path, fd in zip(paths, fds, strict=True):
            take_lock(fd, path, deadline)
        yield fds


@contextmanager
def receive_locks(channel, message):
    msg, fds, flags, _ = socket.recv_fds(channel, len(message), len(LOCKS))
    try:
        if msg != message or flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC):
            raise StopRun("invalid C4 lock transfer")
        if len(fds) != len(LOCKS):
            raise StopRun("incomplete C4 lock transfer")
        for fd in fds:
            os.set_inheritable(fd, False)
        yield tuple(fds)
    finally:
        for fd in fds:
            os.close(fd)


def pid_identity(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    return {"pid": pid, "start_ticks": int(fields[19]), "pgid": int(fields[2])}


@contextmanager
def pid_handle(identity):
    fd = None
    try:
        if identity is not None:
            try:
                fd = os.pidfd_open(identity["pid"])
                if pid_identity(identity["pid"]) != identity:
                    os.close(fd)
                    fd = None
            except (FileNotFoundError, ProcessLookupError):
                if fd is not None:
                    os.close(fd)
                fd = None
        yield fd
    finally:
        if fd is not None:
            os.close(fd)


def alive(identity):
    with pid_handle(identity) as fd:
        return fd is not None and not select.select([fd], [], [], 0)[0]


def signal_pid(identity, sig):
    with pid_handle(identity) as fd, suppress(ProcessLookupError):
        if fd is not None:
            signal.pidfd_send_signal(fd, sig)


def inventory(path, *, allow_stale=False):
    record = json.loads(path.read_text())
    if (
        not isinstance(record["boot_id"], str)
        or str(uuid.UUID(record["boot_id"])) != record["boot_id"]
        or not WORKER_UNIT.fullmatch(record["unit"])
        or not all(
            record[k] is None
            or (
                all(
                    type(record[k][f]) is int and record[k][f] > 0
                    for f in ("pid", "start_ticks", "pgid")
                )
                and record[k]["pid"] < 2**31  # pidfd_open takes a Linux pid_t.
            )
            for k in ("driver", "keeper", "launcher")
        )
        or record["driver"] is None
        or record["keeper"] is None
    ):
        raise StopRun("invalid C4 launch identity")
    if record["boot_id"] != BOOT.read_text().strip():
        if allow_stale:
            return None
        raise StopRun("C4 launch identity is from a different boot")
    return record


@contextmanager
def publication_lock(path, deadline):
    # The worker root exists even if C4 setup could not create or write its scratch directory.
    root = path.parent.parent
    with open_lock(root, os.O_RDONLY | os.O_DIRECTORY) as fd:
        take_lock(fd, root, deadline)
        yield


def optional_inventory(path):
    # Callers hold the publication lock. Old-boot PIDs and unit names confer no custody.
    try:
        return inventory(path, allow_stale=True)
    except (FileNotFoundError, PermissionError):
        return None


def publish_launch(path, record):
    # A new lease cannot overwrite an unresolved scope, even after the old keeper exits.
    with publication_lock(path, time.time()):
        old = optional_inventory(path)
        if old and (
            any(alive(old[key]) for key in ("driver", "keeper", "launcher"))
            or not unit_empty(old["unit"], time.time() + 2)
        ):
            raise StopRun("unresolved C4 launch identity; run the production interlock")
        publish(path, record)


def keep(channel, cutoff, path, unit, driver, *, watchdog, paths=LOCKS, lease=LEASE):
    """Acquire the locks and share their descriptions; EOF does not end the lease."""
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})

    hard = time.monotonic() + cutoff - time.time() if cutoff else None

    def renew():
        nonlocal expires
        remaining = min(lease, cutoff - time.time(), hard - time.monotonic()) if cutoff else lease
        if remaining <= 0:
            raise StopRun("C4 lease already expired")
        expires = time.monotonic() + remaining
        signal.setitimer(signal.ITIMER_REAL, remaining)

    expires = 0
    renew()
    # Prepublish the exact service ID, even if submission later fails or races cancellation.
    record = dict(
        boot_id=BOOT.read_text().strip(),
        unit=unit,
        driver=driver,
        keeper=pid_identity(os.getpid()),
        launcher=None,
    )
    publish_launch(path, record)
    with ExitStack() as stack:
        driver_fd = stack.enter_context(pid_handle(driver))
        if driver_fd is None or select.select([driver_fd], [], [], 0)[0]:
            raise StopRun("C4 driver exited before taking custody")
        fds = stack.enter_context(locks(paths, time.time()))
        channel.setblocking(False)
        with suppress(OSError):
            socket.send_fds(channel, [b"READY"], fds)
        connected = True
        while (remaining := expires - time.monotonic()) > 0 and (
            not cutoff or time.time() < cutoff
        ):
            watchdog()
            try:
                readable, _, _ = select.select(
                    [channel] if connected else [], [], [], min(1, remaining)
                )
                if readable:
                    msg = channel.recv(8)
                    if msg == b"R":
                        return 0
                    if (
                        msg == b"H"
                        and time.monotonic() < expires
                        and not select.select([driver_fd], [], [], 0)[0]
                    ):
                        renew()
                    connected = bool(msg)
            except OSError:
                connected = False
    return 1


def bounded(args, seconds):
    return ["timeout", "--signal=KILL", f"{max(0.000001, seconds):.6f}s", *args]


def query(args, deadline, *, check=True):
    seconds = min(2, deadline - time.time())
    if seconds <= 0:
        raise StopRun("C4 handoff deadline reached")
    return subprocess.run(
        bounded(args, seconds),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=seconds + 0.2,
        check=check,
    )


def systemctl(unit, args, deadline, *, check=True):
    return query(["systemctl", "--user", *args, "--", unit], deadline, check=check)


def unit_empty(unit, deadline):
    result = systemctl(
        unit, ["show", "-p", "ActiveState", "-p", "ControlGroup", "-p", "Job"], deadline
    )
    props = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    cgroup = SLICE / unit
    if (
        props.get("ActiveState") not in ("inactive", "failed")
        or props.get("Job") != ""
        or props.get("ControlGroup") not in ("", f"/{cgroup.relative_to('/sys/fs/cgroup')}")
    ):
        return False
    try:
        return "populated 0" in (cgroup / "cgroup.events").read_text().splitlines()
    except FileNotFoundError:
        return True


def retry_manager(probe, deadline):
    """Return None on repeated manager-command failure, not on a successful busy result."""
    # Leave the rest of the handoff budget for the independent clearance probes.
    for attempt in range(3):
        try:
            return probe(deadline)
        except (OSError, subprocess.SubprocessError):
            if attempt < 2:
                time.sleep(min(0.25, max(0, deadline - time.time())))
    return None


def finish(unit, deadline, *, handoff=False):
    def probe(action):
        return retry_manager(action, deadline) if handoff else action(deadline)

    def empty(when):
        return unit_empty(unit, when)

    if probe(empty) is True:
        return
    # KillMode=control-group also covers descendants which have called setsid().
    probe(lambda when: systemctl(unit, ["stop", "--no-block"], when, check=handoff))
    while probe(empty) is False:
        time.sleep(0.1)


def gpu_idle(deadline):
    active = query(
        ["nvidia-smi", "--id", GPU, "--query-compute-apps=pid", "--format=csv,noheader"], deadline
    )
    kfd = any(p.name.isdecimal() for p in Path("/sys/class/kfd/kfd/proc").iterdir())
    return not active.stdout.strip() and not kfd


def verify_handoff(settled, deadline):
    clean_since = None
    while time.time() < deadline:
        try:
            clear = settled(deadline) and gpu_idle(deadline)
        except (OSError, StopRun, subprocess.SubprocessError):
            clear = False
        if clear:
            now = time.monotonic()
            if clean_since is None:
                clean_since = now
            if now - clean_since >= 5 and time.time() < deadline:
                return
        else:
            clean_since = None
        time.sleep(min(1, max(0, deadline - time.time())))
    raise StopRun("GPU or worker clearance unverified by deadline")


def notify_watchdog():
    address = os.environ["NOTIFY_SOCKET"]
    if address.startswith("@"):
        address = "\0" + address[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as channel:
        channel.sendto(b"WATCHDOG=1", address)


def start_worker(channel, launch_by, args):
    channel.settimeout(max(0.001, launch_by - time.time()))
    with receive_locks(channel, b"READY") as fds:
        if time.time() >= launch_by:
            raise StopRun("C4 worker launch expired")
        return subprocess.Popen([*args, *map(str, fds)], stdin=subprocess.DEVNULL, pass_fds=fds)


def guard(path, unit, launch_by, end, args, channel):
    """Independent service guard; manager watchdog bounds a stuck guard as well."""
    if time.time() >= launch_by or Path("/proc/self/cgroup").read_text().strip() != (
        f"0::/{(SLICE / unit).relative_to('/sys/fs/cgroup')}"
    ):
        return 125
    record = inventory(path)
    if record["unit"] != unit or not alive(record["driver"]) or not alive(record["keeper"]):
        return 125
    signal.signal(signal.SIGTERM, lambda _sig, _frame: None)
    monotonic_end = time.monotonic() + end - time.time() if end else 0
    child = start_worker(channel, launch_by, args)
    while True:
        status = child.poll()
        if status is not None:
            return status
        if (
            not alive(record["driver"])
            or not alive(record["keeper"])
            or (end and (time.time() >= end or time.monotonic() >= monotonic_end))
        ):
            # Returning stops the whole service (ExitType=main), not just this leader.
            return 124
        notify_watchdog()
        time.sleep(0.25)


def replay_command(py, args):
    # Execute the very bytes given to the bootstrap for its own receipt, too.
    bootstrap = (
        "import sys; entry = sys.argv.pop(1); "
        'source = open(entry, "rb").read(); exec(compile(source, entry, "exec")); '
        "run(Path(entry), source)"
    )
    return [py, "-u", "-c", bootstrap, HERE / "pinned.py", *args]


def queue(py, units, fds):
    """Run every probe, input validation, replay, and report in the owned worker scope."""
    work = Path(os.environ["PI_WORKER_ROOT"]) / "c4exp"
    work.joinpath("tmp").mkdir(exist_ok=True)
    work.joinpath("cache").mkdir(exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    for unit in units:
        verify_handoff(lambda _deadline: True, time.time() + 12)
        with Path("/proc/meminfo").open() as info:
            available = next(
                int(line.split()[1]) * 1024 for line in info if line.startswith("MemAvailable:")
            )
        cgroup = SLICE / Path("/proc/self/cgroup").read_text().strip().rsplit("/", 1)[-1]
        for group in (cgroup, *cgroup.parents):
            if not group.is_relative_to("/sys/fs/cgroup"):
                break
            limit = (
                (group / "memory.max").read_text().strip()
                if (group / "memory.max").exists()
                else "max"
            )
            if limit != "max":
                available = min(available, int(limit) - int((group / "memory.current").read_text()))
        if available < 45 * 1024**3:
            raise StopRun("host or worker memory headroom below 45 GiB")
        # The smoke run takes seconds and fails before the replay loads any weights.
        for name, args in ((f"{unit} smoke", ["--smoke", unit]), (unit, [unit])):
            with (work / f"{unit}.log").open("ab") as log:
                run = subprocess.run(
                    replay_command(py, args), stdout=log, stderr=log, pass_fds=fds, check=False
                )
            if run.returncode:
                raise StopRun(f"{name} failed; see {unit}.log in the private c4exp directory")
    return 0


def worker_command(path, unit, launch_by, end, py, units):
    return [
        "systemd-run",
        "--user",
        "--quiet",
        "--wait",
        "--pipe",
        "--collect",
        "--slice=app.slice",
        f"--unit={unit}",
        f"--working-directory={os.getcwd()}",
        "--property=Type=exec",
        "--property=KillMode=control-group",
        "--property=TimeoutStartSec=5s",
        "--property=TimeoutStopSec=4s",
        "--property=WatchdogSec=16s",
        "--property=WatchdogSignal=SIGKILL",
        "--property=UMask=0077",
        "--property=StandardOutput=journal",
        "--property=StandardError=journal",
        *(f"--setenv={key}={os.environ[key]}" for key in ENV),
        sys.executable,
        __file__,
        "guard",
        str(path),
        unit,
        str(launch_by),
        str(end),
        sys.executable,
        __file__,
        "queue",
        py,
        *units,
    ]


def submit_worker(path, unit, launch_by, end, py, units):
    # Register the PID that will exec systemd-run before it can send the start request.
    # If handoff wins this lock, it either sees this PID or stops our driver first.
    with publication_lock(path, launch_by):
        record = inventory(path)
        if (
            time.time() >= launch_by
            or record["unit"] != unit
            or record["launcher"] is not None
            or not alive(record["driver"])
            or not alive(record["keeper"])
        ):
            raise StopRun("C4 worker submission expired or lost custody")
        record["launcher"] = pid_identity(os.getpid())
        publish(path, record)
    os.execvp("systemd-run", worker_command(path, unit, launch_by, end, py, units))


def reap_submitter(client, deadline, *, grace=0.0):
    try:
        return client.wait(timeout=max(0, min(grace, deadline - time.time())))
    except subprocess.TimeoutExpired:
        client.kill()
        return client.wait(timeout=max(0, deadline - time.time()))


def launch(path, end, py, units):
    # Give the independent manager watchdog time to reap a stopped keeper by end + 240.
    cutoff = end + 220 if end else 0
    unit = f"{UNIT_PREFIX}{uuid.uuid4().hex}.service"
    channel, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with channel, peer:
        keeper = subprocess.Popen(
            [
                "systemd-run",
                "--user",
                "--quiet",
                "--wait",
                "--pipe",
                "--collect",
                "--slice=app.slice",
                f"--unit={unit.removesuffix('.service')}-lease.service",
                "--property=Type=exec",
                "--property=WatchdogSec=10s",
                "--property=WatchdogSignal=SIGKILL",
                sys.executable,
                __file__,
                "keeper",
                str(cutoff),
                str(path),
                unit,
                json.dumps(pid_identity(os.getpid())),
            ],
            stdin=peer,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        peer.close()
        channel.settimeout(8)
        record = None
        client = None
        try:
            with receive_locks(channel, b"READY") as fds:
                record = inventory(path)
                launch_by = min(time.time() + 5, end) if end else time.time() + 5
                sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                with sender, receiver:
                    client = subprocess.Popen(
                        [
                            sys.executable,
                            __file__,
                            "submit",
                            str(path),
                            unit,
                            str(launch_by),
                            str(end),
                            py,
                            *units,
                        ],
                        stdin=receiver,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    receiver.close()
                    socket.send_fds(sender, [b"READY"], fds)
            next_probe = time.monotonic() + 6  # Let the manager complete the five-second start.
            while client.poll() is None:
                if end and time.time() >= end:
                    break
                if time.monotonic() >= next_probe:
                    # An unreaped submitter does not justify renewing a dead/stalled service.
                    active = systemctl(
                        unit, ["show", "-p", "ActiveState", "--value"], time.time() + 2
                    )
                    if active.stdout.strip() != "active":
                        break
                    next_probe = time.monotonic() + 3
                channel.sendall(b"H")
                time.sleep(1)
        finally:
            # No renewals during teardown. Both the manager and the kernel must report exit.
            deadline = min(time.time() + 25, cutoff) if cutoff else time.time() + 25
            try:
                if client is not None:
                    reap_submitter(client, deadline, grace=1)
                    finish(unit, deadline)
                    verify_handoff(lambda when: unit_empty(unit, when), deadline)
                if record is not None:
                    channel.sendall(b"R")
                    if keeper.wait(timeout=max(0, deadline - time.time())) != 0:
                        raise StopRun("C4 keeper did not acknowledge release")
            finally:
                # The lease itself is manager-owned; killing its waiter does not release it.
                reap_submitter(keeper, deadline)
        if end and time.time() >= end:
            return 0
        if client.returncode:
            raise StopRun("C4 worker failed; see private unit logs or the user journal")
        return 0


def stop_recorded_worker(record, deadline):
    unit = record["unit"]
    signal_pid(record["driver"], signal.SIGTERM)
    grace = min(deadline, time.time() + 30)
    while alive(record["driver"]) and time.time() < grace:
        time.sleep(0.1)
    if alive(record["driver"]):
        signal_pid(record["driver"], signal.SIGKILL)
    while alive(record["driver"]):
        if time.time() >= deadline:
            raise StopRun("C4 driver did not exit")
        time.sleep(0.1)
    # Registration is excluded by the publication lock. Stop submissions before
    # settling the manager job, which can outlive the client that enqueued it.
    signal_pid(record["launcher"], signal.SIGKILL)
    while alive(record["launcher"]):
        if time.time() >= deadline:
            raise StopRun("C4 submitter did not exit")
        time.sleep(0.1)
    finish(unit, deadline, handoff=True)
    signal_pid(record["keeper"], signal.SIGKILL)


def workers_empty(deadline):
    # Check for C4 jobs that may outlive their recorded submitters or lock users.
    units = query(
        [
            "systemctl",
            "--user",
            "list-units",
            "--all",
            "--full",
            "--plain",
            "--no-legend",
            f"{UNIT_PREFIX}*.service",
        ],
        deadline,
    )
    return all(
        unit_empty(unit, deadline)
        for line in units.stdout.splitlines()
        if (words := line.split()) and WORKER_UNIT.fullmatch(unit := words[0])
    )


def lock_users(path, deadline):
    # The interlock has both files open, so even an otherwise unused inode has a user.
    return {int(pid) for pid in query(["fuser", str(path)], deadline).stdout.split()}


def lock_users_clear(paths, deadline):
    users = [lock_users(path, deadline) for path in paths]
    return all(pids == {os.getpid()} for pids in users)


def is_c4_lock_user(pid):
    proc = Path(f"/proc/{pid}")
    with suppress(OSError):
        if any(part.startswith(UNIT_PREFIX) for part in (proc / "cgroup").read_text().split("/")):
            return True
    try:
        argv = (proc / "cmdline").read_bytes().split(b"\0", 3)
    except OSError:
        return False
    if len(argv) < 2:
        return False
    # Match the invoked script, not an arbitrary argument. Production uses the same
    # supervisor but must never be stopped while it is about to exec with inherited locks.
    return argv[1] == os.fsencode(HERE / "launch.sh") or (
        argv[1] == os.fsencode(HERE / "supervise.py")
        and len(argv) >= 3
        and argv[2] in (b"launch", b"keeper", b"submit", b"guard", b"queue")
    )


def stop_c4_lock_users(paths, deadline):
    users = set().union(*(lock_users(path, deadline) for path in paths))
    for pid in users - {os.getpid()}:
        with suppress(ProcessLookupError, FileNotFoundError), pid_handle(pid_identity(pid)) as fd:
            if fd is not None and is_c4_lock_user(pid):
                signal.pidfd_send_signal(fd, signal.SIGKILL)


def handoff_inventory(path):
    # Unlike worker admission, handoff may proceed without a usable launch identity.
    try:
        return inventory(path, allow_stale=True)
    except (OSError, ValueError, KeyError, TypeError, RecursionError, StopRun):
        return None


def clear_for_production(path, channel, deadline):
    # Exclude prepublication races through clearance and transfer. A launch admitted after
    # transfer must acquire the same GPU locks before it can submit a worker.
    with publication_lock(path, deadline), open_gpu_locks(LOCKS) as fds:
        record = handoff_inventory(path)
        if record is not None:
            stop_recorded_worker(record, deadline)
        else:
            # This scan authorizes only signals to recognized C4 users. Clearance below
            # still requires fresh probes, even if this first scan fails or races exit.
            with suppress(OSError, subprocess.SubprocessError):
                stop_c4_lock_users(LOCKS, deadline)
        for lock, fd in zip(LOCKS, fds, strict=True):
            take_lock(fd, lock, deadline)

        def settled(when):
            empty = retry_manager(workers_empty, when)
            if empty is False:
                return False
            if record is None:
                return lock_users_clear(LOCKS, when)
            return empty is True or (
                not any(alive(record[key]) for key in ("driver", "launcher", "keeper"))
                and lock_users_clear(LOCKS, when)
            )

        verify_handoff(settled, deadline)
        # Publication records identity, not clearance. Transfer needs no scratchpad write.
        socket.send_fds(channel, [b"R"], fds)


def production(path, command, deadline):
    # PM6's independent cutoff and FD transfer avoid both indefinite restart waits and an
    # unlock/reacquire gap. The watchdog never encloses the production command itself.
    seconds = deadline - time.time()
    if seconds <= 0 or not command:
        raise StopRun("handoff requires a production command and an unexpired cutoff")
    stop_by = time.monotonic() + seconds
    kill_by = stop_by - min(0.2, seconds / 2)  # Reserve time to reap the watchdog.
    receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with receiver, sender:
        watchdog = subprocess.Popen(
            bounded(
                [sys.executable, __file__, "clear", str(path), str(sender.fileno()), str(deadline)],
                kill_by - time.monotonic(),
            ),
            pass_fds=(sender.fileno(),),
            start_new_session=True,
        )
        try:
            status = watchdog.wait(timeout=max(0, kill_by - time.monotonic()))
        except subprocess.TimeoutExpired:
            # GNU timeout can itself wait for a process stuck in the kernel after SIGKILL.
            with suppress(ProcessLookupError):
                os.killpg(watchdog.pid, signal.SIGKILL)
            watchdog.wait(timeout=max(0, stop_by - time.monotonic()))
            raise StopRun("C4 production handoff did not clear within four minutes") from None
        if status or time.monotonic() >= stop_by or time.time() >= deadline:
            raise StopRun("C4 production handoff did not clear within four minutes")
        receiver.setblocking(False)
        with receive_locks(receiver, b"R") as fds:
            for fd in fds:
                os.set_inheritable(fd, True)
            os.execvp(command[0], command)


def interrupted(_sig, _frame):
    # Do not interrupt a finite cleanup twice.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    raise StopRun("C4 interrupted")


def main(args):
    mode, *args = args
    if mode == "keeper":
        cutoff, path, unit, driver = args
        with socket.socket(fileno=0) as channel:
            return keep(
                channel,
                float(cutoff),
                Path(path),
                unit,
                json.loads(driver),
                watchdog=notify_watchdog,
            )
    if mode == "guard":
        path, unit, launch_by, end, *command = args
        with socket.socket(fileno=0) as channel:
            return guard(Path(path), unit, float(launch_by), float(end), command, channel)
    if mode == "queue":
        py, *units, queue_fd, gpu_fd = args
        return queue(py, units, (int(queue_fd), int(gpu_fd)))
    if mode == "check":
        py, *units = args
        os.execv(py, replay_command(py, ["--check", *units]))
    if mode == "clear":
        path, fd, deadline = args
        with socket.socket(fileno=int(fd)) as channel:
            clear_for_production(Path(path), channel, float(deadline))
        return 0
    if mode == "production":
        path, started, *command = args
        elapsed = time.clock_gettime(time.CLOCK_BOOTTIME) - float(started)
        return production(Path(path), command, time.time() + 240 - elapsed)
    if mode == "submit":
        path, unit, launch_by, end, py, *units = args
        return submit_worker(Path(path), unit, float(launch_by), float(end), py, units)
    if mode == "launch":
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupted)
        path, end, py, *units = args
        return launch(Path(path), float(end), py, units)
    raise StopRun("unknown C4 supervisor mode")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, StopRun, subprocess.SubprocessError) as error:
        diagnostics(f"C4: {error}")
        sys.exit(1)
