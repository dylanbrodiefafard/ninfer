"""Reading, weighting and refusals of the expert counts history tool on small invented histories."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import pytest

from tools.debug.mistral5_nano.expert_counts_history import main, read_history

SESSION = '{"type":"session","version":1}\n'


def table(*counts: int) -> str:
    """Base64 of LEB128 numbers."""
    data = bytearray()
    for count in counts:
        rest = count
        while rest >= 128:
            data.append(rest % 128 + 128)
            rest //= 128
        data.append(rest)
    return base64.b64encode(data).decode()


def band(lanes: tuple[int, int], columns: int, routes: list[int], uses: list[int]) -> dict:
    return {
        "lanes": lanes,
        "rounds": max(uses),
        "columns": columns,
        "mean_lanes": lanes[0],
        "routes": table(*routes),
        "uses": table(*uses),
    }


def record(*bands: dict, **changes) -> str:
    fields = {
        "type": "expert_counts",
        "start": 1000,
        "end": 1600,
        "layers": 2,
        "experts": 4,
        "top_k": 2,
        "bands": bands,
        "draft_columns": 5,
        "draft_routes": table(5, 5, 0, 0),
        "draft_uses": table(3, 2, 0, 0),
        "prefill_tokens": 8,
        "prefill_routes": table(8, 8, 0, 0, 0, 8, 8, 0),
    }
    return json.dumps({**fields, **changes}) + "\n"


# Two kinds of rounds that add up to 100 columns.
FIRST_INTERVAL = record(
    band((1, 2), 40, [40, 40, 0, 0, 40, 0, 40, 0], [10, 10, 0, 0, 10, 0, 10, 0]),
    band((7, 11), 60, [60, 60, 0, 0, 60, 0, 60, 0], [5, 20, 0, 0, 20, 0, 5, 0]),
)
# Ten times the synthetic column count, which must not outweigh the group's weight.
SECOND_INTERVAL = record(
    band((12, 16), 1000, [0, 0, 1000, 1000, 1000, 0, 0, 1000], [0, 0, 50, 50, 50, 0, 0, 50])
)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "history.jsonl"
    path.write_text(text)
    return path


def combined(tmp_path: Path, text: str, *arguments: str) -> tuple[int, ...]:
    output = tmp_path / "default.counts"
    history = write(tmp_path, text)
    assert main(["combine", str(history), *arguments, "--output", str(output)]) == 0
    words = struct.unpack("<12Q", output.read_bytes())
    assert words[:4] == (int.from_bytes(b"NIXCOUNT", "little"), 2, 4, 2)
    return words[4:]


def test_groups_count_by_weight_and_not_by_traffic(tmp_path: Path) -> None:
    arguments = ["--group", "60:0", "--group", "40:1", "--columns", "1000"]
    counts = combined(tmp_path, SESSION + FIRST_INTERVAL + SESSION + SECOND_INTERVAL, *arguments)
    assert counts == (600, 600, 400, 400, 1000, 0, 600, 400)
    # An existing file, such as the one the server keeps, is not replaced.
    output = tmp_path / "default.counts"
    before = output.read_bytes()
    history = str(tmp_path / "history.jsonl")
    assert main(["combine", history, *arguments, "--output", str(output)]) == 1
    assert output.read_bytes() == before


def test_intervals_of_a_group_count_by_their_columns(tmp_path: Path) -> None:
    counts = combined(
        tmp_path,
        SESSION + FIRST_INTERVAL + SECOND_INTERVAL,
        "--group",
        "1:0-1",
        "--columns",
        "1100",
    )
    assert counts[:4] == (100, 100, 1000, 1000)


def test_uses_weigh_experts_by_rounds(tmp_path: Path) -> None:
    # 15 and 30 of 45 uses in the first layer, 30 and 15 in the second.
    arguments = ["--group", "1:0", "--columns", "450", "--by", "uses"]
    assert combined(tmp_path, SESSION + FIRST_INTERVAL, *arguments) == (
        300,
        600,
        0,
        0,
        600,
        0,
        300,
        0,
    )


@pytest.mark.parametrize("kept", [10, 200])
def test_torn_records_are_skipped(tmp_path: Path, kept: int) -> None:
    torn = FIRST_INTERVAL[:kept]
    text = SESSION + torn + "\n" + SESSION + SECOND_INTERVAL + torn
    intervals, broken = read_history(write(tmp_path, text))
    assert [interval.columns for interval in intervals] == [1000]
    assert broken == 2


def test_list_shows_every_interval(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list", str(write(tmp_path, SESSION + FIRST_INTERVAL + SECOND_INTERVAL))]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(maxsplit=8)[3:] for line in lines[1:]] == [
        ["10.0", "100", "5.0", "5", "8", "1-2: 10, 7-11: 20"],
        ["10.0", "1000", "12.0", "5", "8", "12-16: 50"],
    ]


@pytest.mark.parametrize(
    "text",
    [
        "notes\n",
        '{"type":"session","version":2}\n',
        SESSION + FIRST_INTERVAL + record(band((1, 2), 1, [1, 1], [1, 1]), layers=1, experts=2),
        SESSION + record(band((1, 2), 1, [1, 1], [1, 1])),
        SESSION,
    ],
)
def test_unusable_histories_write_nothing(tmp_path: Path, text: str) -> None:
    output = tmp_path / "default.counts"
    history = write(tmp_path, text)
    assert main(["combine", str(history), "--group", "1:0", "--output", str(output)]) == 1
    assert not output.exists()


@pytest.mark.parametrize("group", ["1", "0:0", "1:0,0", "1:3-1", "x:0", "nan:0"])
def test_bad_groups_are_refused(tmp_path: Path, group: str) -> None:
    history = write(tmp_path, SESSION + FIRST_INTERVAL)
    with pytest.raises(SystemExit):
        main(["combine", str(history), "--group", group, "--output", str(tmp_path / "out")])
