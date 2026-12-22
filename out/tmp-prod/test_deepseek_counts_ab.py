import math

import deepseek_counts_ab as ab
import pytest
from test_deepseek_pack_gate import config


@pytest.fixture(autouse=True)
def restore_gates(monkeypatch):
    for module, names in (
        (ab.balance, ("BUILD", "ROOT", "NAME", "PARTS", "ENTRY")),
        (ab.pack, ("BUILD", "MARGIN_BUILDS")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))


def test_the_container_gets_both_inputs_and_this_script(tmp_path):
    ab.bind_modules(tmp_path)
    counts = {"path": "/private/counts.txt", "sha256": "0"}
    argv = ab.launch_argv(config() | {"counts": counts}, tmp_path)
    assert f"type=bind,src=/private/counts.txt,dst={ab.COUNTS},readonly" in argv
    assert any(item.endswith("dst=/contexts,readonly") for item in argv)
    assert "/gate/deepseek_counts_ab.py --worker" in argv[-4]
    assert any(f"volume-subpath={ab.BUILD.name}" in item for item in argv)
    assert argv.index("sh") > argv.index(config()["image"]) > argv.index("--mount")


def test_counts_are_read_once_per_expert():
    assert ab.counts_lines("# x\n\n0:3 7\n39:383 0\n") == {(0, 3): 7, (39, 383): 0}
    with pytest.raises(RuntimeError, match="second"):
        ab.counts_lines("0:3 7\n0:3 8\n")


def rows(c, ms, count):
    out = []
    for batch in range(count):
        timing = {"type": "timing", "batch": batch, "c": c, "k": 3, "valid": True}
        out.append(timing | {"replay_ms": ms + 1, "settlement_ms": 1})
        out += [{"type": "round", "batch": batch, "published": 2} for _ in range(c)]
    return out


def test_rates_use_the_rounds_that_had_every_lane(monkeypatch):
    mixed = rows(4, 20, 150) + [row | {"batch": row["batch"] + 1000} for row in rows(3, 5, 500)]
    value = ab.width_rates(mixed, 4)
    assert value["rounds"] == 150
    assert value["round_ms"] == pytest.approx(20)
    assert value["tok_s"] == pytest.approx(400)
    assert value["draft"] == {"3": [150, 20]}
    monkeypatch.setattr(ab, "MIN_ROUNDS", 151)
    with pytest.raises(RuntimeError, match="only 150"):
        ab.width_rates(mixed, 4)


def test_the_interval_needs_every_pair():
    pairs = [
        {arm: {"cells": {"x": {"tok_s": 100 * (1 + gain * (arm == "counts"))}}} for arm in ab.ARMS}
        for gain in (0.04, 0.05, 0.05, 0.06)
    ]
    mean, low, high = ab.compare(pairs, "x", "tok_s")
    assert low < 5 < high and mean == pytest.approx(5, abs=0.1)
    assert math.isinf(ab.compare(pairs[:3], "x", "tok_s")[2])
