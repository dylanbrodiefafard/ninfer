"""Torn-line handling of the Flash-Next speculation-log analyzer."""

from __future__ import annotations

from tools.debug.qwen3_8_flash_next.analyze_speculation_log import records


def test_scalar_torn_line_is_a_gap(tmp_path) -> None:
    log = tmp_path / "speculation.jsonl"
    log.write_text(
        '{"type": "session", "version": 1}\n42\n{"type": "drops"\n{"type": "drops", "count": 0}\n',
        encoding="utf-8",
    )
    kinds = [kind for _, kind, _ in records([log])]
    assert kinds == ["session", "gap", "gap", "drops"]
