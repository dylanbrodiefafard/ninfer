import json

import deepseek_counts_ab as ab
import pytest
from test_deepseek_pack_gate import config


@pytest.fixture(autouse=True)
def restore_gates(monkeypatch):
    for name in ("ROOT", "NAME", "PARTS", "ENTRY"):
        monkeypatch.setattr(ab.balance, name, getattr(ab.balance, name))


def test_the_container_gets_both_inputs_and_this_script(tmp_path):
    ab.bind_modules(tmp_path)
    counts = {"path": "/private/counts.txt", "sha256": "0"}
    argv = ab.launch_argv(config() | {"placement_counts": counts}, tmp_path, "pair-2")
    assert f"type=bind,src=/private/counts.txt,dst={ab.pack.COUNTS},readonly" in argv
    assert any(item.endswith("dst=/contexts,readonly") for item in argv)
    assert argv[-1] == "--only=pair-2"
    # The servers' logs quote private requests.
    assert f"type=bind,src={ab.pack.PRIVATE}/counts-ab/{config()['pack']},dst=/logs" in argv
    assert "/gate/deepseek_counts_ab.py --worker" in argv[-4]
    assert any(f"volume-subpath={ab.pack.BUILD.name}" in item for item in argv)
    assert argv.index("sh") > argv.index(config()["image"]) > argv.index("--mount")


def test_the_arms_differ_only_in_the_counts(monkeypatch):
    counts = {"path": "/private/counts.txt", "sha256": "ab"}
    served = [*config()["argv"]["new"], *ab.pack.counts_option(counts), "--last", "1"]
    monkeypatch.setattr(ab.pack, "seal", lambda *_, **__: {"argv": {"new": served}})
    arms = ab.seal("a", "/private/counts.txt")["argv"]
    assert arms["counts"] == served
    assert "ab:/packs/placement-counts.txt" in served
    assert arms["compiled"] == [*config()["argv"]["new"], "--last", "1"]


def test_news_requests_lose_their_answer_schema(tmp_path):
    rows = [{"id": f"bias:{n}", "request": {"messages": [n], "response_format": {}}} for n in "ab"]
    (tmp_path / "bias.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert ab.news_request("bias:b", tmp_path) == {"messages": ["b"]}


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
    assert value["tok_s"] == pytest.approx(400)
    assert value["draft"] == {"3": [150, 20]}
    monkeypatch.setattr(ab, "MIN_ROUNDS", 151)
    assert "missing" in ab.width_rates(mixed, 4)


def cell(tok_s, **draft):
    return {"tok_s": tok_s, "tokens_per_round": 2, "draft": {k[1:]: v for k, v in draft.items()}}


def test_a_thin_cell_leaves_out_its_pair_alone():
    pairs = [
        {"compiled": {"cells": {"x": cell(100)}}, "counts": {"cells": {"x": cell(tok_s)}}}
        for tok_s in (104, 105, 105, 106)
    ]
    mean, low, high, count = ab.compare(pairs, "x", "tok_s")
    assert low < 5 < high and mean == pytest.approx(5, abs=0.1) and count == 4
    pairs[0]["counts"]["cells"]["x"] = {"missing": "few"}
    assert ab.compare(pairs, "x", "tok_s")[3] == 3
    for pair in pairs:
        pair["compiled"]["cells"]["x"] = {"missing": "few"}
    assert ab.compare(pairs, "x", "tok_s") is None


def test_round_times_are_compared_at_equal_draft_lengths():
    # The second arm is 10% faster at every length, but drafts longer.
    old, new = cell(1, k1=[90, 10], k3=[10, 20]), cell(1, k1=[10, 9], k3=[90, 18], k5=[5, 30])
    assert ab.equal_draft_ratio(old, new) == pytest.approx(0.9)
