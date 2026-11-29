"""Torn-line and timing-record handling of the Flash-Next speculation-log analyzer."""

from __future__ import annotations

import json

from tools.debug.qwen3_8_flash_next.analyze_speculation_log import (
    HELPER_COSTS,
    HELPER_PRIORS,
    START_K,
    Analysis,
    latest_route_snapshot,
    records,
)


def test_scalar_torn_line_is_a_gap(tmp_path) -> None:
    log = tmp_path / "speculation.jsonl"
    log.write_text(
        '{"type": "session", "version": 1}\n42\n{"type": "drops"\n{"type": "drops", "count": 0}\n',
        encoding="utf-8",
    )
    kinds = [kind for _, kind, _ in records([log])]
    assert kinds == ["session", "gap", "gap", "drops"]


def test_timing_records_average_per_cell(tmp_path) -> None:
    log = tmp_path / "speculation.jsonl"
    rows = [
        {"type": "session", "version": 1},
        {
            "type": "timing",
            "batch": 1,
            "c": 8,
            "k": 3,
            "helper": True,
            "split": True,
            "valid": True,
            "replay_ms": 20.0,
            "tail_misses": 3,
            "link_5090_mb": 9.0,
            "wait_5090_ms": 1.0,
            "busy_r9700_ms": 12.0,
            "wait_r9700_ms": 4.0,
            "lead_r9700_ms": 2.0,
            "helper_routes": 400,
            "link_r9700_mb": 2.0,
        },
        {
            "type": "timing",
            "batch": 2,
            "c": 8,
            "k": 3,
            "helper": True,
            "split": True,
            "valid": True,
            "replay_ms": 22.0,
            "tail_misses": 1,
            "link_5090_mb": 5.0,
            "wait_5090_ms": 3.0,
            "busy_r9700_ms": 14.0,
            "wait_r9700_ms": 2.0,
            "lead_r9700_ms": 2.0,
            "helper_routes": 500,
            "link_r9700_mb": 3.0,
        },
        {
            "type": "timing",
            "batch": 4,
            "c": 8,
            "k": 3,
            "helper": True,
            "split": True,
            "valid": False,
            "replay_ms": 30.0,
            "tail_misses": 0,
            "link_5090_mb": 1.0,
            "wait_5090_ms": 0.0,
            "busy_r9700_ms": 0.0,
            "wait_r9700_ms": 0.0,
            "lead_r9700_ms": 0.0,
            "helper_routes": 0,
            "link_r9700_mb": 1.0,
        },
        {
            "type": "timing",
            "batch": 3,
            "c": 1,
            "k": 0,
            "helper": False,
            "split": False,
            "valid": True,
            "replay_ms": 8.0,
            "tail_misses": 2,
            "link_5090_mb": 4.0,
        },
    ]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    analysis = Analysis(HELPER_COSTS, START_K, HELPER_PRIORS)
    analysis.scan([log])
    cells = analysis.report()["cells"]
    assert cells["helper/C8"]["round_timing_ms"]["K3-split"] == {
        "batches": 2,
        "invalid_batches": 1,
        "replay_ms": 21.0,
        "tail_misses": 2.0,
        "link_5090_mb": 7.0,
        "wait_5090_ms": 2.0,
        "busy_r9700_ms": 13.0,
        "wait_r9700_ms": 3.0,
        "lead_r9700_ms": 2.0,
        "helper_routes": 450.0,
        "link_r9700_mb": 2.5,
    }
    assert cells["primary/C1"]["round_timing_ms"]["K0"] == {
        "batches": 1,
        "invalid_batches": 0,
        "replay_ms": 8.0,
        "tail_misses": 2.0,
        "link_5090_mb": 4.0,
    }


def test_route_directory_resolves_to_its_newest_snapshot(tmp_path) -> None:
    for name in ("routes-000009-100.json", "routes-000010-90.json", "routes-000002-300.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    assert latest_route_snapshot(tmp_path).name == "routes-000010-90.json"
    explicit = tmp_path / "routes-000002-300.json"
    assert latest_route_snapshot(explicit) == explicit


def test_empty_route_directory_has_no_snapshot(tmp_path) -> None:
    assert latest_route_snapshot(tmp_path) is None
