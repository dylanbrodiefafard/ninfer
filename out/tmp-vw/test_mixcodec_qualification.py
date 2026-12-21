"""Device-free checks for booking, sealed evidence and physical-copy correlation."""

import csv
import json
import subprocess as sp
import sys
import time
from itertools import chain
from pathlib import Path
from typing import ClassVar

import pytest
from mixcodec_dma import correlate, table, tags
from mixcodec_inputs import BASE, baseline
from mixcodec_qual import DEFERRED, Attempt, Cell, Interrupted, campaign, load, run_booking, stamp


@pytest.fixture
def booking(tmp_path, monkeypatch):
    seal = tmp_path / "seal.json"
    sealed_file = tmp_path / "sealed-file"
    sealed_file.write_text("fixed fixture")
    seal.write_text(
        json.dumps(
            {
                "roles": {"cuda_uuid": "nvidia", "hot": {"uuid": "hot"}, "cold": {"uuid": "cold"}},
                "files": {"test": {"path": str(sealed_file), "stat": stamp(sealed_file)}},
            }
        )
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "nvidia")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "hot,cold")
    monkeypatch.setenv("NINFER_QUAL_BOOKING_END_EPOCH", str(int(time.time()) + 680))
    monkeypatch.setenv("NINFER_QUAL_STOP_LAUNCH_EPOCH", str(int(time.time()) + 620))
    return seal, tmp_path / "results"


class Fake:
    visits: ClassVar[list[str]] = []
    exit_codes: ClassVar[dict[str, int]] = {}

    def __init__(self, _seal, root):
        self.root = root

    def result(self, cell):
        return self.root / "passed" / f"{cell}.json"

    def run(self, cell, attempt):
        self.visits.append(cell.name)
        attempt.run(
            "child", sys.executable, "-c", f"raise SystemExit({self.exit_codes.get(cell.name, 0)})"
        )


def test_owner_scope_and_atomic_resume(booking):
    seal, results = booking
    names = [cell.name for cell in campaign()]
    assert {"C-full-prefill", "B-w0-full", "B-live-decomp-full", "D-trace-replay"} <= set(names)
    assert not set(names) & DEFERRED.keys()
    assert names.index("E-admission") < names.index("C-replay") < names.index("B-w0-full")
    cells = [Cell("A", 1), Cell("B", 1, ("A",))]
    Fake.visits.clear()
    run_booking(results, seal, cells, "A", None, Fake)
    assert Fake.visits == ["A"]
    assert not (results / "passed/B.json").exists()
    receipt = load(results / "passed/A.json")
    assert receipt["status"] == "pass"
    assert "child.log" in receipt["artifacts"]
    run_booking(results, seal, cells, None, None, Fake)
    assert Fake.visits == ["A", "B"]
    assert "D-replay-code-namespace" in load(results / "ledger.json")["deferred"]


def test_skip_is_failed_and_cannot_auto_resume(booking):
    seal, results = booking
    cells = [Cell("A", 1), Cell("B", 1)]
    Fake.visits.clear()
    Fake.exit_codes["A"] = 77
    try:
        with pytest.raises(ValueError, match="exited 77"):
            run_booking(results, seal, cells, None, None, Fake)
        assert not (results / "passed/A.json").exists()
        with pytest.raises(ValueError, match="diagnose offline"):
            run_booking(results, seal, cells, None, None, Fake)
        assert Fake.visits == ["A"]
    finally:
        Fake.exit_codes.clear()
    run_booking(results, seal, cells, None, "A", Fake)
    assert Fake.visits == ["A", "A", "B"]


def test_booking_does_not_start_a_block_that_cannot_fit(booking, monkeypatch):
    seal, results = booking
    monkeypatch.setenv("NINFER_QUAL_BOOKING_END_EPOCH", str(int(time.time()) + 120))
    monkeypatch.setenv("NINFER_QUAL_STOP_LAUNCH_EPOCH", str(int(time.time()) + 60))
    Fake.visits.clear()
    run_booking(results, seal, [Cell("ABBA", 2)], None, None, Fake)
    assert not Fake.visits
    assert not (results / "passed/ABBA.json").exists()


def test_child_timeout_joins_the_process_group(tmp_path):
    cap = Attempt(tmp_path, time.time() + 0.5)
    with pytest.raises(Interrupted, match="timed out"):
        cap.run("hang", sys.executable, "-c", "import time; time.sleep(60)")
    assert not (tmp_path / "outcome.json").exists()


def sample(role, span, predecessor, successor, offset, *, writer_start=50):
    common = (
        f"dma profile=decomp span={span} role={role} pci={role}-pci round=1 slot=0 "
        f"columns=8 compute_stream={offset + 15:x} response_stream={offset + 16:x} "
        "exported_event=0x123 mixed=1 joined=1 records=42:0/1,43:1/1"
    )
    lines = [
        f"{common} ticket={predecessor} wait_export=0",
        f"{common} ticket={successor} wait_export={predecessor}",
    ]
    process = {"Process_Id": "2", "Thread_Id": "8"}

    def span_row(start, end):
        return {"Start_Timestamp": str(offset + start), "End_Timestamp": str(offset + end)}

    def mark(stream, ticket, label, begin, end):
        return (
            process | span_row(begin, end) | {"Function": f"ninfer-dma:{stream:x}:{ticket}:{label}"}
        )

    markers = [
        mark(offset + 16, predecessor, "export", 1, 15),
        mark(offset + 15, successor, "wait", 19, 29),
        mark(offset + 15, successor, "compute", 30, 39),
    ]
    apis = [
        process | span_row(begin, end) | {"Function": kind, "Correlation_Id": str(offset + i)}
        for i, (begin, end, kind) in enumerate(
            ((3, 7, "hipMemcpyAsync"), (20, 24, "hipStreamWaitEvent"), (34, 37, "hipLaunchKernel")),
            1,
        )
    ]
    agent = "99" if role == "hot" else "101"
    copies = [
        span_row(10, 45)
        | {
            "Direction": "DEVICE_TO_HOST",
            "bytes": str(8 * 5120 * 2),
            "Correlation_Id": str(offset + 1),
            "Source_Agent_Id": agent,
        }
    ]
    kernels = [
        span_row(writer_start, 60)
        | {
            "Kernel_Name": "mixed_merge_kernel",
            "Correlation_Id": str(offset + 3),
            "Agent_Id": agent,
        }
    ]
    return lines, markers, apis, copies, kernels


def test_trace_requires_actual_copy_timestamps_and_distinct_agents():
    rows = [
        sample(role, span, i * 8 + 1, i * 8 + 3, i * 100)
        for i, (role, span) in enumerate(
            (("hot", "encoder"), ("hot", "tail"), ("cold", "encoder"), ("cold", "tail"))
        )
    ]
    logs, markers, apis, copies, kernels = [
        list(chain.from_iterable(column)) for column in zip(*rows, strict=True)
    ]
    groups = tags(
        "\n".join(logs), {role: {"pci": f"{role}-pci"} for role in ("hot", "cold")}, "replay"
    )
    evidence = correlate(groups, markers, apis, copies, kernels)
    assert len(evidence) == 4
    assert evidence[0]["witnesses"][0]["copy"]["Correlation_Id"] == "1"
    with pytest.raises(ValueError, match="payload activity"):
        correlate(groups, markers, apis, copies[1:], kernels)
    with pytest.raises(ValueError, match="payload activity"):
        correlate(groups, markers, apis, [copies[0], *copies], kernels)
    kernels[0]["Start_Timestamp"] = "44"
    with pytest.raises(ValueError, match="raced"):
        correlate(groups, markers, apis, copies, kernels)
    kernels[0]["Start_Timestamp"] = "50"
    copies[0]["Start_Timestamp"] = "25"
    with pytest.raises(ValueError, match="no physical DMA overlap"):
        correlate(groups, markers, apis, copies, kernels)


def test_profiler_output_uses_host_subdirectory(tmp_path):
    nested = tmp_path / "hostname"
    nested.mkdir()
    with (nested / "7_marker_api_trace.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["Function", "Thread_Id"])
        writer.writeheader()
        writer.writerow(dict(Function="ninfer-dma:ab:42:wait", Thread_Id="7"))
    assert table(tmp_path, "marker_api") == [
        {"Function": "ninfer-dma:ab:42:wait", "Thread_Id": "7"}
    ]


def test_baseline_rehearsal_patches_the_real_before_tree(tmp_path):
    root = Path(__file__).resolve().parents[2]
    for path in ("dspark.cpp", "p5.cpp"):
        rel = Path("tools/parity/deepseek_v4_1_flash") / path
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(sp.check_output(["git", "show", f"{BASE}:{rel}"], cwd=root))
    baseline(tmp_path, root)
    p5 = (tmp_path / "tools/parity/deepseek_v4_1_flash/p5.cpp").read_text()
    assert "--expert-map-out" in p5 and 'summary["kv_capacity_pages"]' in p5
