from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.bench import run_serve_concurrency as bench
from tools.bench import run_serve_corpus as corpus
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


def test_nano_mtp_serves_the_speculative_corpus(tmp_path: Path) -> None:
    points, args = nano_args(tmp_path, "--suite", "corpus-makespan")
    point = next(
        point
        for point in points
        if point.speculative_mode == "mtp3" and point.suite == "corpus-makespan"
    )
    names = {job.fixture.name for job in bench.build_jobs(point, corpus.load_fixtures(), args)}
    assert set(corpus.block_fixture_names("dflash")) == names


def test_forced_width_is_a_recorded_adaptive_control(tmp_path: Path) -> None:
    points, args = nano_args(
        tmp_path, "--mode", "mtp3", "--adaptive-draft", "--qualify-draft-tokens", "0"
    )
    (point,) = points
    assert point.adaptive_draft and point.forced_draft_tokens == 0
    assert point.key.startswith("mistral5_nano_mtp3_adaptive_forced0_")
    command = bench.server_command(Path("ninfer-serve"), point, tmp_path / "log.jsonl", args)
    assert command[command.index("--qualify-draft-tokens") + 1] == "0"
    with pytest.raises(CampaignError, match="needs --adaptive-draft"):
        nano_args(tmp_path, "--qualify-draft-tokens", "1")
    with pytest.raises(CampaignError, match="exceeds"):
        nano_args(tmp_path, "--mode", "mtp2", "--adaptive-draft", "--qualify-draft-tokens", "3")


def test_qwen4_35b_uses_its_table_and_full_head(tmp_path: Path) -> None:
    artifact = tmp_path / "35b.ninfer"
    artifact.write_bytes(b"")
    common = [
        "--artifact",
        f"qwen4_35b_a3b={artifact}",
        "--suite",
        "decode-saturation",
        "--concurrency",
        "4",
        "--output",
        str(tmp_path / "out"),
        "--mode",
        "dflash7",
        "--adaptive-draft",
    ]
    args = bench.parse_args(common)
    bench.validate_args(args)
    with pytest.raises(CampaignError, match="requires --ngram-table"):
        bench.build_points(bench.parse_artifacts(args.artifact), args)
    args = bench.parse_args([*common, "--ngram-table", str(tmp_path / "table.bin")])
    (point,) = bench.build_points(bench.parse_artifacts(args.artifact), args)
    assert point.kv_dtype == "nvfp4"
    command = bench.server_command(Path("ninfer-serve"), point, tmp_path / "log.jsonl", args)
    assert command[command.index("--ngram-table") + 1] == str(tmp_path / "table.bin")
    assert "--lm-head-draft" not in command
    assert bench.proposal_head(point, args) == "full"


def test_chain_log_report_rejects_a_log_without_batches(tmp_path: Path) -> None:
    points, _args = nano_args(
        tmp_path, "--mode", "mtp3", "--adaptive-draft", "--qualify-draft-tokens", "2"
    )
    (point,) = points
    log = tmp_path / "chain.jsonl"
    log.write_text(
        '{"type": "session", "version": 3}\n{"type": "start", "selection": "forced"}\n',
        encoding="utf-8",
    )
    with pytest.raises(CampaignError, match="no batches"):
        bench.chain_log_report(log, point, {"requests": 0, "completion_tokens": 0})


def chain_log_lines(*records: dict) -> str:
    return "".join(json.dumps(record) + "\n" for record in records)


def test_width_checks_ignore_warm_up_batches(tmp_path: Path) -> None:
    # A warm-up request (id 1) drafts K2; the measured request (id 2) only ever sees a roomless
    # compulsory K0 batch, so neither a forced K2 control nor an adaptive point has evidence.
    def batch(number: int, arm: int, selection: str, role: str | None) -> dict:
        record = {
            "type": "batch",
            "batch": number,
            "c": 1,
            "arm": arm,
            "selection": selection,
            "seconds": 0.01,
            "discarded": False,
            "timing": "clean",
        }
        if role is not None:
            record["role"] = role
        return record

    def row(number: int, request: int, cap: int, published: int) -> dict:
        return {
            "type": "row",
            "batch": number,
            "request": request,
            "row": 0,
            "cap": cap,
            "published": published,
            "complete": True,
            "predicted": 1.0,
            "mask_valid": True,
        }

    def request(number: int, output: int) -> dict:
        return {
            "type": "request",
            "request": number,
            "output_tokens": output,
            "outcome": "completed",
        }

    totals = {"requests": 1, "completion_tokens": 2}
    for selection, role, extra in (
        ("forced", None, ("--qualify-draft-tokens", "2")),
        ("adaptive", "use", ()),
    ):
        points, _args = nano_args(tmp_path, "--mode", "mtp3", "--adaptive-draft", *extra)
        (point,) = points
        log = tmp_path / f"{selection}.jsonl"
        log.write_text(
            chain_log_lines(
                {"type": "session", "version": 3},
                {"type": "start", "selection": selection},
                batch(1, 2, selection, role),
                row(1, 1, 3, 3),
                request(1, 4),
                batch(2, 0, selection, "compulsory" if role else None),
                row(2, 2, 0, 1),
                request(2, 2),
                {"type": "drops", "count": 0},
            ),
            encoding="utf-8",
        )
        with pytest.raises(CampaignError, match="measured"):
            bench.chain_log_report(log, point, totals)


def test_decode_wave_speedup_includes_the_drain() -> None:
    def report(c: int, steady: float, wave: float) -> dict:
        return {
            "target": "t",
            "weights_id": "w",
            "speculative_mode": "m",
            "sampling_mode": "s",
            "suite": "decode-wave",
            "concurrency": c,
            "metrics": {
                "wave_decode_tokens_per_second": wave,
                "steady": {"decode_tokens_per_second": steady},
            },
        }

    reports = [report(1, 100.0, 90.0), report(4, 300.0, 180.0)]
    bench.add_speedups(reports)
    assert reports[1]["speedup_vs_c1"] == pytest.approx(2.0)


def test_corpus_seed_blocks_are_separate_streams(tmp_path: Path) -> None:
    points, args = nano_args(tmp_path, "--suite", "corpus-makespan")
    point = next(point for point in points if point.suite == "corpus-makespan")
    fixtures = corpus.load_fixtures()
    published = bench.build_jobs(point, fixtures, args)
    assert {job.seed for job in published} == set(corpus.SEEDS)
    args.seed_block = 1
    other = bench.build_jobs(point, fixtures, args)
    assert not {job.seed for job in other} & set(corpus.SEEDS)
    assert [job.case_index for job in other] != [job.case_index for job in published]
    assert sorted(job.case_index for job in other) == sorted(job.case_index for job in published)
