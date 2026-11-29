"""Server route-profile reader checks on synthetic snapshots shaped like the adaptive server's."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.convert.qwen3_8_flash_next.generate_expert_helper_profile import read_server_profile

NVFP4_RECORD_BYTES = 2764800
F3_RECORD_BYTES = 1996800


def snapshot(rounds: int, nvfp4: tuple[int, int], f3: tuple[int, int], hit_rate: float) -> dict:
    """Snapshot with `lookups` spread over record 0 of layer 0, as the server writes it."""
    rows = [[0] * 512 for _ in range(48)]
    rows[0][0] = nvfp4[0] + f3[0]
    return {
        "version": 1,
        "identity": {"model_id": "qwen3.8-flash-next", "weights_id": "f3-fp8-nvfp4"},
        "uptime_s": 12.5,
        "rounds": rounds,
        "codecs": {
            "nvfp4": {"decode_lookups": nvfp4[0], "decode_misses": nvfp4[1]},
            "f3g32": {"decode_lookups": f3[0], "decode_misses": f3[1]},
        },
        "hit_rate": hit_rate,
        "miss_bytes": nvfp4[1] * NVFP4_RECORD_BYTES + f3[1] * F3_RECORD_BYTES,
        "decode_lookups": rows,
        "movement": {"mode": "adaptive", "epochs": 0},
    }


def write(path: Path, profile: dict) -> Path:
    path.write_text(json.dumps(profile), encoding="utf-8")
    return path


def test_startup_snapshot_before_any_lookup_reports_zero_hit_rate(tmp_path: Path) -> None:
    counts, _, _ = read_server_profile(write(tmp_path / "s.json", snapshot(0, (0, 0), (0, 0), 0.0)))
    assert sum(counts) == 0


def test_adaptive_snapshot_with_no_nvfp4_misses_is_accepted(tmp_path: Path) -> None:
    profile = snapshot(30000, (2000, 0), (26000, 30), 1 - 30 / 28000)
    counts, _, _ = read_server_profile(write(tmp_path / "s.json", profile))
    assert sum(counts) == 28000


def test_hit_rate_that_disagrees_with_the_counters_is_rejected(tmp_path: Path) -> None:
    profile = snapshot(30000, (2000, 0), (26000, 30), 1.0)
    with pytest.raises(ValueError, match="hit_rate"):
        read_server_profile(write(tmp_path / "s.json", profile))
