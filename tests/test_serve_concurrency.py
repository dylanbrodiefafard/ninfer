from __future__ import annotations

from pathlib import Path

import pytest

from tools.bench import run_serve_concurrency as bench
from tools.bench.run_serve_corpus import CampaignError


def nano_args(tmp_path: Path, *extra: str) -> tuple[list[bench.Point], object]:
    artifact = tmp_path / "nano.ninfer"
    artifact.write_bytes(b"")
    args = bench.parse_args(
        [
            "--artifact",
            f"mistral5_nano={artifact}",
            "--suite",
            "decode-saturation",
            "--concurrency",
            "1",
            "--output",
            str(tmp_path / "out"),
            *extra,
        ]
    )
    bench.validate_args(args)
    return bench.build_points(bench.parse_artifacts(args.artifact), args), args


def test_nano_runs_mtp_with_fp8_kv_and_its_own_draft_head(tmp_path: Path) -> None:
    points, args = nano_args(tmp_path, "--sampling", "p-less", "--adaptive-draft")
    assert [point.speculative_mode for point in points] == ["ordinary", "mtp3"]
    assert {point.kv_dtype for point in points} == {"fp8"}
    mtp = points[1]
    command = bench.server_command(Path("ninfer-serve"), mtp, tmp_path / "log.jsonl", args)
    assert command[command.index("--kv-dtype") + 1] == "fp8"
    assert command[command.index("--spec") + 1] == "mtp"
    assert command[command.index("--draft-tokens") + 1] == "3"
    assert "--adaptive-draft" in command
    assert "--lm-head-draft" not in command
    # The server's default drafter is MTP, so ordinary decoding disables it explicitly.
    ordinary = bench.server_command(Path("ninfer-serve"), points[0], tmp_path / "log.jsonl", args)
    assert ordinary[ordinary.index("--spec") + 1] == "none"
    assert "--draft-tokens" not in ordinary and "--adaptive-draft" not in ordinary


def test_modes_and_kv_storage_follow_the_target(tmp_path: Path) -> None:
    with pytest.raises(CampaignError, match="does not apply"):
        nano_args(tmp_path, "--mode", "dflash7")
    with pytest.raises(CampaignError, match="not supported"):
        nano_args(tmp_path, "--kv-dtype", "nvfp4")
    with pytest.raises(CampaignError, match="no corpus"):
        nano_args(tmp_path, "--suite", "corpus-makespan")
