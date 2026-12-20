"""Progress signals for host and Docker qualification workloads (no payload reads)."""

import os
import subprocess as sp
import time
from contextlib import suppress
from pathlib import Path

PROC = Path("/proc")
HELPER_BUSY = tuple(
    Path(f"/sys/bus/pci/devices/0000:{slot}:00.0/gpu_busy_percent") for slot in ("03", "16")
)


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
    def __init__(self, work, heartbeat, container_id, gpu_uuid):
        self.work = work
        self.heartbeat = heartbeat
        self.container_id = container_id
        self.gpu_uuid = gpu_uuid
        self.pid = None
        self.next_gpu_sample = 0
        self.counters = {}
        self.sizes = output_sizes(work)
        self.beat = self.heartbeat_stamp()

    def heartbeat_stamp(self):
        if self.heartbeat is not None:
            with suppress(FileNotFoundError):
                return self.heartbeat.stat().st_mtime_ns
        return None

    def container_pid(self):
        if self.container_id is None or self.pid is not None:
            return self.pid
        with suppress(FileNotFoundError, sp.SubprocessError):
            identifier = self.container_id.read_text().strip()
            pid = sp.check_output(
                ["docker", "inspect", "--format", "{{.State.Pid}}", identifier],
                text=True,
                stderr=sp.DEVNULL,
                timeout=2,
            )
            self.pid = int(pid) or None
        return self.pid

    def gpu_active(self):
        now = time.monotonic()
        if self.gpu_uuid is None or now < self.next_gpu_sample:
            return False
        self.next_gpu_sample = now + 5
        # GPU callers hold the exclusive qualification locks; do not query in CPU-only jobs.
        for path in HELPER_BUSY:
            with suppress(OSError, ValueError):
                if int(path.read_text()) > 0:
                    return True
        with suppress(OSError, ValueError, sp.SubprocessError):
            return (
                int(
                    sp.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            self.gpu_uuid,
                            "--query-gpu=utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        stderr=sp.DEVNULL,
                        timeout=2,
                    )
                )
                > 0
            )
        return False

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
