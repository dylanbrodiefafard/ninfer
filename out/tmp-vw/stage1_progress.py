"""Progress signals for host and Docker qualification workloads (no payload reads)."""

import json
import os
import subprocess as sp
import time
from concurrent.futures import Future
from contextlib import suppress
from pathlib import Path
from threading import Thread

PROC = Path("/proc")
PROBE_TIMEOUT = 2


class Probe:
    """Poll one in-flight sample without waiting, even if the subprocess cannot be reaped."""

    def __init__(self, interval, *, advisory=True):
        self.interval = interval
        self.advisory = advisory
        self.next_sample = 0
        self.sample_deadline = 0
        self.pending = None
        self.expired = False
        self.timeouts = 0

    def expire(self):
        if not self.expired:
            self.expired = True
            self.timeouts += 1

    def take(self):
        """Consume a finished reading or account for an expired one without starting a probe."""
        if self.pending is None:
            return None
        now = time.monotonic()
        if not self.pending.done():
            if now >= self.sample_deadline:
                self.expire()
            return None
        pending, self.pending = self.pending, None
        try:
            finished, value = pending.result()
        except sp.TimeoutExpired:
            self.expire()
            return None
        if finished > self.sample_deadline:
            self.expire()
        # Advisory progress goes stale, but a timely safety result must be delivered
        # even if the consumer polled late: it may report a violation.
        if not self.expired and (not self.advisory or now <= self.sample_deadline + self.interval):
            return value
        return None

    def poll(self, sample, *args):
        result = self.take()
        now = time.monotonic()
        if self.pending is None and now >= self.next_sample:
            self.next_sample = now + self.interval
            self.sample_deadline = now + PROBE_TIMEOUT
            self.expired = False
            pending = Future()
            self.pending = pending

            def run():
                try:
                    value = sample(*args)
                    pending.set_result((time.monotonic(), value))
                except Exception as error:
                    pending.set_exception(error)

            # A driver can block kill/reap as well as the original read. Never join here.
            Thread(target=run, daemon=True).start()
        return result


def probe_output(command):
    with suppress(OSError, sp.SubprocessError):
        return sp.check_output(command, stderr=sp.DEVNULL, timeout=PROBE_TIMEOUT)
    return None


def nvidia_active(uuid):
    output = probe_output(
        [
            "nvidia-smi",
            "-i",
            uuid,
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if output is not None:
        with suppress(ValueError):
            return int(output) > 0
    return False


def amd_active(pcis):
    output = probe_output(["rocm-smi", "--showbus", "--showuse", "--json"])
    if output is not None:
        with suppress(ValueError):
            cards = json.loads(output)
            if not isinstance(cards, dict):
                return False
            for row in cards.values():
                if isinstance(row, dict) and str(row.get("PCI Bus")).lower() in pcis:
                    with suppress(TypeError, ValueError):
                        if int(row.get("GPU use (%)")) > 0:
                            return True
    return False


def processes(session, container_pid):
    """Include both the keeper's session and descendants of Docker's detached init."""
    rows = {}
    children = {}
    roots = [container_pid] if container_pid else []
    for path in PROC.iterdir():
        if not path.name.isdecimal():
            continue
        with suppress(OSError):
            # comm can contain spaces and parentheses; the final ')' ends that field.
            fields = (path / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
            pid = int(path.name)
            rows[pid] = (int(fields[19]), sum(int(fields[i]) for i in (11, 12, 13, 14)))
            children.setdefault(int(fields[1]), []).append(pid)
            if int(fields[3]) == session:
                roots.append(pid)
    seen = set()
    while roots:
        pid = roots.pop()
        if pid in seen or pid not in rows:
            continue
        seen.add(pid)
        roots.extend(children.get(pid, ()))
        start, cpu = rows[pid]
        disk = 0
        with suppress(OSError):
            disk = sum(
                int(line.split()[1])
                for line in (PROC / str(pid) / "io").read_text().splitlines()
                if line.startswith(("read_bytes:", "write_bytes:"))
            )
        yield (pid, start), (cpu, disk)


def output_sizes(work):
    paths = [work / "stage.log"]
    for directory, _, files in os.walk(work / "tmpdir"):
        paths.extend(Path(directory) / name for name in files)
    sizes = {}
    for path in paths:
        with suppress(FileNotFoundError):
            sizes[path] = path.stat().st_size
    return sizes


class Progress:
    def __init__(self, work, heartbeat, container_id, gpu_uuid, helper_pcis):
        self.work = work
        self.heartbeat = heartbeat
        self.container_id = container_id
        self.gpu_uuid = gpu_uuid
        self.helper_pcis = helper_pcis
        self.pid = None
        self.docker = Probe(interval=1)
        self.nvidia = Probe(interval=5)
        self.amd = Probe(interval=5)
        self.counters = {}
        self.sizes = output_sizes(work)
        self.beat = self.heartbeat_stamp()

    def heartbeat_stamp(self):
        if self.heartbeat is not None:
            with suppress(FileNotFoundError):
                return self.heartbeat.stat().st_mtime_ns
        return None

    def inspect_container(self):
        with suppress(FileNotFoundError, ValueError):
            identifier = self.container_id.read_text().strip()
            output = probe_output(["docker", "inspect", "--format", "{{.State.Pid}}", identifier])
            if output is not None:
                return int(output) or None
        return None

    def container_pid(self):
        if self.container_id is not None and self.pid is None:
            self.pid = self.docker.poll(self.inspect_container)
        return self.pid

    def gpu_active(self):
        # CPU-only jobs never query devices. Poll both vendors independently of one another.
        if self.gpu_uuid is None:
            return False
        nvidia = self.nvidia.poll(nvidia_active, self.gpu_uuid)
        amd = self.amd.poll(amd_active, self.helper_pcis)
        return bool(nvidia or amd)

    def advanced(self, session):
        counters = dict(processes(session, self.container_pid()))
        progress = any(
            cpu > old_cpu or disk > old_disk
            for key, (cpu, disk) in counters.items()
            for old_cpu, old_disk in (self.counters.get(key, (0, 0)),)
        )
        self.counters = counters
        sizes = output_sizes(self.work)
        progress |= any(size > self.sizes.get(path, -1) for path, size in sizes.items())
        self.sizes = sizes
        beat = self.heartbeat_stamp()
        progress |= beat is not None and beat != self.beat
        self.beat = beat
        return progress or self.gpu_active()
