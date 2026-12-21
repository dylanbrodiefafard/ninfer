"""Joins, rates and checks of the adaptive chain controller's speculation-log analyzer."""

from __future__ import annotations

import io
import json

import pytest

from tools.debug.adaptive_chain.analyze_chain_log import analyze, report


def write(path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def batch(number, arm, seconds, selection="adaptive", role="use", discarded=False):
    row = {
        "type": "batch",
        "batch": number,
        "c": 2,
        "arm": arm,
        "selection": selection,
        "seconds": seconds,
        "discarded": discarded,
        "timing": "clean",
    }
    if selection == "adaptive":
        row["role"] = role
    return row


def row(
    number, published, complete=True, predicted=2.0, mask_valid=True, cap=7, index=0, request=1
):
    return {
        "type": "row",
        "batch": number,
        "request": request,
        "row": index,
        "cap": cap,
        "published": published,
        "complete": complete,
        "predicted": predicted,
        "mask_valid": mask_valid,
    }


def test_rates_roles_and_calibration(tmp_path) -> None:
    log = tmp_path / "chain.jsonl"
    write(
        log,
        [
            {"type": "session", "version": 3},
            {"type": "start", "backend": "dflash", "selection": "adaptive", "ceiling": 7},
            batch(1, 3, 0.010, role="anchor"),
            row(1, 3),
            row(1, 1, complete=False, index=1),
            batch(2, 3, 0.010),
            row(2, 4, predicted=3.0),
            row(2, 2, index=1),
            batch(3, 0, 0.004, selection="forced", discarded=True),
            row(3, 0, complete=False, cap=0),
            row(3, 0, complete=False, cap=0, index=1),
            {"type": "request", "request": 1, "outcome": "completed", "output_tokens": 8},
            {"type": "request", "request": 2, "outcome": "completed", "output_tokens": 4},
            {"type": "drops", "count": 0},
        ],
    )
    (session,) = analyze([log])
    assert session.batches == 3 and session.rows == 6 and session.unjoined_rows == 0
    assert session.discarded == 1 and session.incomplete_rows == 1
    assert session.roomless == 1 and session.roomless_drafting == 0
    assert session.integrity_errors() == []
    assert session.cells[(2, "adaptive", 3)].published == 10
    assert session.cells[(2, "adaptive", 3)].rate() == pytest.approx(500.0)
    assert session.roles["anchor"].rounds == 1 and session.roles["use"].rounds == 1
    calibration = session.calibration[3]
    assert calibration.walks == 3 and calibration.published == 9
    assert calibration.predicted == pytest.approx(7.0)
    text = io.StringIO()
    report([session], text)
    assert "exploration: 50.0% of adaptive rounds" in text.getvalue()


def test_rows_must_follow_their_batch(tmp_path) -> None:
    log = tmp_path / "chain.jsonl"
    write(
        log,
        [
            {"type": "session", "version": 3},
            batch(1, 1, 0.01),
            row(2, 1),
        ],
    )
    with log.open("a", encoding="utf-8") as torn:
        torn.write('{"type": "batch"\n')
    (session,) = analyze([log])
    assert session.unjoined_rows == 1 and session.gaps == 1


def test_rejects_other_schemas(tmp_path) -> None:
    log = tmp_path / "chain.jsonl"
    write(log, [{"type": "session", "version": 1}])
    with pytest.raises(ValueError, match="schema 1"):
        analyze([log])


def test_integrity_fails_closed(tmp_path) -> None:
    log = tmp_path / "chain.jsonl"
    # A header and start record alone: no batches and no terminal drops record.
    write(log, [{"type": "session", "version": 3}, {"type": "start", "selection": "forced"}])
    (session,) = analyze([log])
    assert {"no batches", "no terminal drops record"} <= set(session.integrity_errors())
    write(
        log,
        [
            {"type": "session", "version": 3},
            batch(1, 1, 0.01),
            row(1, 2),
            batch(3, 1, 0.01),
            row(3, 2),
            row(3, 2, index=1),
            {"type": "request", "request": 1, "outcome": "completed", "output_tokens": 9},
            {"type": "drops", "count": 0},
        ],
    )
    (session,) = analyze([log])
    errors = session.integrity_errors()
    assert "1 batches without exactly c rows" in errors
    assert "1 breaks in the batch numbering" in errors
    assert "published 6 tokens but requests account for 8" in errors
