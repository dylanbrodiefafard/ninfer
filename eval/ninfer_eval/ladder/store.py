"""Trial log: the append-only record every ladder result is derived from."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .stats import ItemScores

TRIALS_FILE = "trials.jsonl"


def trial_key(stage: str, item_id: str, arm_id: str) -> str:
    return f"{stage}|{item_id}|{arm_id}"


# Transcript fields of a trial row. They are written to the log and left out of memory, where a
# long job would otherwise hold every reasoning text it has generated.
_TRANSCRIPT_FIELDS = ("content", "reasoning")


def _without_transcript(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in _TRANSCRIPT_FIELDS}


def load_trials(path: Path) -> dict[str, dict[str, Any]]:
    """Read a trial log into one row per trial key, without the transcripts.

    A trial that failed and later succeeded on resume appears twice; the completed row wins.
    A truncated final line, left by a process killed mid-write, is ignored.
    """
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = _without_transcript(json.loads(line))
            except json.JSONDecodeError:
                continue
            previous = rows.get(row["key"])
            if previous is None or previous["status"] != "ok" or row["status"] == "ok":
                rows[row["key"]] = row
    return rows


class TrialStore:
    """Thread-safe trial log. Completed trials are the resume state of a job."""

    def __init__(self, path: Path):
        self._rows = load_trials(path)
        self._lock = threading.Lock()
        self._file = path.open("a", encoding="utf-8")

    def close(self) -> None:
        with self._lock:
            self._file.close()

    def completed(self, key: str) -> bool:
        with self._lock:
            row = self._rows.get(key)
            return row is not None and row["status"] == "ok"

    def append(self, row: dict[str, Any]) -> dict[str, Any]:
        """Write a trial row to the log and return the transcript-free row kept in memory."""
        kept = _without_transcript(row)
        with self._lock:
            self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._file.flush()
            previous = self._rows.get(row["key"])
            if previous is None or previous["status"] != "ok" or row["status"] == "ok":
                self._rows[row["key"]] = kept
        return kept

    def rows(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._rows.values())


def item_scores(rows: Iterable[dict[str, Any]], arms: Iterable[str]) -> list[ItemScores]:
    """Group completed main-stage trials into per-family score tables over the given arms."""
    arm_ids = list(arms)
    by_family: dict[str, dict[str, dict[str, int]]] = {}
    for row in rows:
        if row["stage"] != "main" or row["status"] != "ok" or row["arm"] not in arm_ids:
            continue
        family = by_family.setdefault(row["family"], {})
        family.setdefault(row["item"], {})[row["arm"]] = int(row["correct"])
    tables = []
    for family in sorted(by_family):
        items = sorted(by_family[family])
        tables.append(
            ItemScores(
                family,
                items,
                {arm: [by_family[family][item].get(arm) for item in items] for arm in arm_ids},
            )
        )
    return tables
