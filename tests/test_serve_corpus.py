from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from tools.bench.run_serve_concurrency import load_server_events
from tools.bench.run_serve_corpus import (
    CampaignError,
    Fixture,
    RunningServer,
    RunSpec,
    ServerLogTail,
    require_server_log_identity,
    summary_row,
    validate_server_start,
)


@pytest.fixture
def request_log_v28(tmp_path: Path) -> Path:
    common = {
        "artifact_type": "ninfer_serve_request_log",
        "schema_version": 28,
        "server_instance_id": "fixture",
    }
    records = [
        dict(
            common,
            event="server_start",
            engine={
                "device": 0,
                "max_context": 262144,
                "kv_capacity": 262144,
                "prefill_chunk": 1024,
                "kv_cache": "nvfp4",
                "cuda_graph": True,
                "prefix_reuse": False,
                "speculative_backend": "none",
                "speculative_draft_window": 0,
                "proposal_head": "none",
            },
            artifact={"target": "qwen3.8-27b", "weights_id": "nvfp4"},
            server={"public_model_id": "fixture-model"},
            sampling_defaults={"greedy": True, "server_overrides": {"p_less": False}},
        ),
        dict(common, event="request_start", request={"request_id": 1}),
        dict(common, event="prefill_step", request_id=1, tokens=1024, prefill_chunk_tokens=1024),
        dict(common, event="request_done", request={"request_id": 1}),
    ]
    path = tmp_path / "requests.jsonl"
    path.write_text("".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8")
    return path


def test_request_log_v28_with_interleaved_prefill_step(request_log_v28: Path) -> None:
    events = load_server_events(request_log_v28, "fixture")
    start, request, done = events
    assert request["event"] == "request_start"
    spec = RunSpec(
        target="qwen3.8-27b",
        model_id="fixture-model",
        artifact=Path("fixture.ninfer"),
        speculative_mode="ordinary",
        speculative_backend="none",
        draft_tokens=0,
        dflash_verify_width=0,
        sampling_mode="greedy",
        fixture=Fixture("fixture", [], False, 1, "fixture"),
        seed=0,
    )
    assert validate_server_start(start, spec, 0, "nvfp4") == ("fixture", "nvfp4")
    with pytest.raises(CampaignError):
        require_server_log_identity(dict(start, schema_version=27), "server_start")

    server = RunningServer([], "localhost", 0, request_log_v28)
    server.tail = ServerLogTail(request_log_v28, Mock(), 0)
    assert server.wait_for_request_done("fixture") == done
    require_server_log_identity(done, "request_done")


def test_summary_retains_one_canonical_weights_id() -> None:
    records = [{"weights_id": "nvfp4", "metrics": {}}]
    row = summary_row(
        "context_profile",
        "qwen3_8_27b",
        "fixture",
        "fixture",
        "ordinary",
        "greedy",
        records,
    )
    assert row["weights_id"] == "nvfp4"

    with pytest.raises(CampaignError):
        summary_row(
            "context_profile",
            "qwen3_8_27b",
            "fixture",
            "fixture",
            "ordinary",
            "greedy",
            [*records, {"weights_id": "selective-fp8", "metrics": {}}],
        )
