"""Exact policy cases of the Flash-Next movement replay on hand-computed synthetic inputs."""

from __future__ import annotations

import pytest

from tools.parity.qwen3_8_flash_next.movement_replay import (
    RAM,
    H,
    P,
    PolicyParams,
    ResidencyState,
    coverage,
    measured_interval,
    plan,
    replay,
    split_epochs,
)

ZERO = [0] * 6
# P cost 1.7, RAM cost 42: the (P, RAM) gain weight is 40.3; H cost 4.5 gives 37.5 for (H, RAM).
PARAMS = PolicyParams(half_life=8.0, guard=10.0)
ZERO_KINDS = {"P-RAM": 0, "H-RAM": 0, "P-H": 0}


def state(loc, lam, codecs=None, volume=0.0, last_move=None) -> ResidencyState:
    return ResidencyState(codecs or [0] * len(loc), list(loc), list(lam), volume, last_move or [])


def test_prior_and_decay() -> None:
    start = ResidencyState.start([0, 0], [P, P], [3, 1], PARAMS)
    assert start.lam == [6.0, 2.0]
    assert start.update([4, 4], PARAMS) == []
    # Delta = 8 = one half-life: lam = lam / 2 + c.
    assert start.lam == [7.0, 5.0]
    assert start.volume == 8.0


def test_hysteresis_stops_the_zip_at_the_first_failure() -> None:
    s = state([P, P, RAM, RAM, RAM, RAM], [10, 1, 100, 3, 0, 0])
    applied = s.update(ZERO, PARAMS)
    # (100 vs 1): 100 >= 17.25 passes; (3 vs 10): 3 >= 28.5 fails, ending the zip.
    assert [(e.kind, e.up, e.down) for e in applied] == [("P-RAM", 2, 1)]
    assert applied[0].gain == pytest.approx(99 * 40.3)
    assert s.loc == [P, RAM, P, RAM, RAM, RAM]


def test_guard_filters_recent_moves_inclusively() -> None:
    lam = [10, 1, 100]
    young = state([P, P, RAM], lam, volume=20.0, last_move=[float("-inf"), 15.0, float("-inf")])
    # Record 1 moved 5 < guard 10 ago, so record 2 pairs with record 0 instead.
    assert [(e.up, e.down) for e in young.update(ZERO[:3], PARAMS)] == [(2, 0)]
    old = state([P, P, RAM], lam, volume=20.0, last_move=[float("-inf"), 10.0, float("-inf")])
    assert [(e.up, e.down) for e in old.update(ZERO[:3], PARAMS)] == [(2, 1)]
    assert old.last_move[1] == old.last_move[2] == 20.0


def test_equal_gains_go_to_the_lower_record_and_the_queue_cap_cuts_the_rest() -> None:
    # Hot RAM records 2 and 3 zip with the tied-cold P records 1 and 0 (higher index is colder).
    s = state([P, P, RAM, RAM], [1, 1, 50, 50])
    capped = PolicyParams(half_life=8.0, guard=10.0, epoch_exchanges=1)
    assert [(e.up, e.down) for e in s.update(ZERO[:4], capped)] == [(2, 1)]
    both = state([P, P, RAM, RAM], [1, 1, 50, 50])
    assert [(e.up, e.down) for e in both.update(ZERO[:4], PARAMS)] == [(2, 1), (3, 0)]


def test_larger_gain_beats_lower_record_index_across_codecs() -> None:
    # Codec 0 diff 20 (gain 806), codec 1 diff 30 (gain 1209); a queue of one keeps codec 1's.
    s = state([P, RAM, P, RAM], [0, 20, 0, 30], codecs=[0, 0, 1, 1])
    capped = PolicyParams(half_life=8.0, guard=10.0, epoch_exchanges=1)
    assert [(e.up, e.down) for e in s.update(ZERO[:4], capped)] == [(3, 2)]


def test_claimed_record_blocks_its_second_pair() -> None:
    # RAM record 2 is the best pick of (P, RAM) (gain 3989.7) and (H, RAM) (3712.5).
    s = state([P, H, RAM], [1, 1, 100])
    applied = s.update(ZERO[:3], PARAMS)
    assert [(e.kind, e.up, e.down) for e in applied] == [("P-RAM", 2, 0)]
    assert s.loc == [RAM, H, P]


def test_closed_gate_skips_only_the_p_h_pair() -> None:
    open_state = state([P, H], [1, 100])
    applied = open_state.update(ZERO[:2], PARAMS)
    assert [(e.kind, e.up, e.down) for e in applied] == [("P-H", 1, 0)]
    assert applied[0].gain == pytest.approx(99 * 2.8)
    closed = PolicyParams(half_life=8.0, guard=10.0, gate_open=False)
    held = state([P, H, RAM], [1, 100, 0])
    assert held.update(ZERO[:3], closed) == []


def test_plan_fills_h_by_count_per_byte_and_skips_what_does_not_fit() -> None:
    codecs = [0, 0, 1, 1, 1]
    counts = [5, 9, 2, 8, 8]
    # P: NVFP4 record 1; F3 record 3 (tie with 4 goes to the lower index).
    # Complement by count/bytes: 4 (8/1.9968M), 0 (5/2.7648M), 2 (2/1.9968M). Budget holds two F3
    # records, so 4 fits, the NVFP4 record 0 does not, and 2 fits.
    assert plan(codecs, counts, (1, 1), 2 * 1_996_800, 1) == [RAM, P, H, P, H]
    # NVFP4 first: record 0 fits and leaves 1.2304 MB, so F3 records 4 and 2 stay in RAM. That
    # order stands while the flex slots hold both, and the ratio order one slot below.
    assert plan(codecs, counts, (1, 1), 2 * 1_996_800, 2) == [H, P, RAM, P, RAM]


def test_coverage_flex_weighting_shares_and_loads() -> None:
    codecs = [1, 1, 1, 1, 0]
    loc = [P, H, RAM, RAM, RAM]
    lam = [0.0, 5.0, 2.0, 1.0, 100.0]
    counts = [10, 20, 30, 40, 50]
    costs = PolicyParams().costs
    # Tail weight 3: weights are 5 (H record 1), 6 (record 2), 3 (record 3); the NVFP4 record 4
    # is never in flex. One slot holds record 2.
    row = coverage(codecs, loc, lam, counts, 1, 3.0, costs)
    assert row["pinned"] == pytest.approx(100.0 * 10 / 150)
    assert row["mirror"] == 0.0
    assert row["tail-flex"] == pytest.approx(100.0 * 30 / 150)
    assert row["helper"] == pytest.approx(100.0 * 20 / 150)
    assert row["tail-mapped"] == pytest.approx(100.0 * 90 / 150)
    assert row["local"] == pytest.approx(100.0 * 40 / 150)
    assert row["load_5090_us"] == pytest.approx(40 * 1.7 + 90 * 42.0)
    assert row["load_r9700_us"] == pytest.approx(20 * 4.5)
    # With weight 1 the H record 1 (weight 5) wins the slot and becomes a mirror.
    row = coverage(codecs, loc, lam, counts, 1, 1.0, costs)
    assert row["mirror"] == pytest.approx(100.0 * 20 / 150)
    assert row["helper"] == 0.0


def test_split_epochs_puts_the_remainder_in_the_last_part() -> None:
    assert split_epochs([7, 3, 0], 2) == [[3, 1, 0], [4, 2, 0]]
    assert split_epochs([5], 1) == [[5]]


def test_startup_placement_is_a_fixed_point_for_proportional_counts() -> None:
    codecs = [0, 0, 0, 1, 1, 1, 1, 1]
    profile = [40, 40, 7, 90, 30, 30, 12, 1]
    fixed = (1, 2)
    budget = 2 * 1_996_800
    # No flex slot: the NVFP4-first order would leave F3 records in RAM, so the ratio order stands.
    loc = plan(codecs, profile, fixed, budget, 0)
    assert {P, H, RAM} == set(loc)
    snapshots = [[0] * 8]
    for _ in range(4):
        snapshots.append([a + 3 * b for a, b in zip(snapshots[-1], profile, strict=True)])
    for epochs in (1, 3):
        reports = replay(
            codecs,
            profile,
            snapshots,
            fixed,
            budget,
            0,
            [0, 2],
            1.0,
            PolicyParams(half_life=100.0, guard=0.0),
            epochs,
        )
        assert all(sum(r["exchanges"].values()) == 0 for r in reports)
        assert all(r["placements"]["adaptive"] == r["placements"]["static"] for r in reports)


def test_replay_rejects_non_cumulative_snapshots() -> None:
    with pytest.raises(ValueError, match="cumulative"):
        replay([0, 0], [1, 1], [[2, 2], [1, 3]], (1, 0), 0, 0, [0], 1.0, PARAMS)


def test_replay_reports_exchanges_and_the_diverging_placements() -> None:
    codecs = [0, 0]
    # Startup profile puts record 0 in P; traffic then goes entirely to record 1.
    reports = replay(codecs, [100, 1], [[0, 0], [0, 400], [0, 800]], (1, 0), 0, 0, [0], 1.0, PARAMS)
    assert reports[0]["exchanges"] == {"P-RAM": 1, "H-RAM": 0, "P-H": 0}
    assert reports[0]["placements"]["adaptive"]["locations"] == {"P": 0, "H": 0, "RAM": 400}
    # After the swap the adaptive placement serves interval 1 from P; the static one does not.
    assert reports[1]["placements"]["adaptive"]["locations"] == {"P": 400, "H": 0, "RAM": 0}
    assert reports[1]["placements"]["static"]["locations"] == {"P": 0, "H": 0, "RAM": 400}
    assert reports[1]["exchanges"] == {"P-RAM": 0, "H-RAM": 0, "P-H": 0}


def test_replay_runs_the_measured_epochs_and_reports_the_measured_interval() -> None:
    codecs = [0, 0]
    lookups = {"P": 0, "mirror": 0, "tail-flex": 0, "H": 0, "mapped": 200}
    exchanges = {"P-RAM": 1, "H-RAM": 0, "P-H": 0}
    epoch = {"rounds": 64, "lookups": lookups, "exchanges": exchanges, "gate_open": True}
    # Two measured epochs of 200 lookups each: the swap lands in the first, as on the server.
    movement = {"locations": [RAM, P], "recent_epochs": [epoch, dict(epoch, exchanges=ZERO_KINDS)]}
    reports = replay(
        codecs,
        [100, 1],
        [[0, 0], [0, 400]],
        (1, 0),
        0,
        0,
        [0],
        1.0,
        PARAMS,
        movements=[None, movement],
    )
    measured = reports[0]["measured"]
    assert reports[0]["exchanges"] == {"P-RAM": 1, "H-RAM": 0, "P-H": 0}
    assert measured["epochs"] == 2
    assert measured["lookups"] == 400
    assert measured["shares"]["tail-mapped"] == 100.0
    assert measured["exchanges"] == {"P-RAM": 1, "H-RAM": 0, "P-H": 0}
    assert measured["location_agreement"] == 100.0


def test_measured_interval_counts_disagreeing_locations() -> None:
    movement = {"locations": [P, H, RAM, RAM], "recent_epochs": []}
    assert measured_interval(movement, [P, H, H, RAM])["location_agreement"] == 75.0


def test_nvfp4_first_startup_placement_is_a_fixed_point() -> None:
    # Fixed P 1/1. The ratio order admits F3 records 3 and 4 and leaves NVFP4 record 1 in RAM; the
    # NVFP4-first order admits record 1 and leaves F3 records 3, 4 and 5 in RAM, so a startup flex
    # count of 3 selects it. The policy ranks each codec separately and plans no exchange from it.
    codecs = [0, 0, 1, 1, 1, 1]
    profile = [50, 10, 90, 40, 30, 1]
    budget = 2 * 1_996_800
    assert plan(codecs, profile, (1, 1), budget, 1) == [P, RAM, P, H, H, RAM]
    loc = plan(codecs, profile, (1, 1), budget, 3)
    assert loc == [P, H, P, RAM, RAM, RAM]
    snapshots = [[0] * 6]
    for _ in range(3):
        snapshots.append([a + 2 * b for a, b in zip(snapshots[-1], profile, strict=True)])
    reports = replay(
        codecs, profile, snapshots, (1, 1), budget, 3, [0], 1.0, PolicyParams(half_life=100.0)
    )
    assert all(sum(r["exchanges"].values()) == 0 for r in reports)
    assert all(r["placements"]["adaptive"] == r["placements"]["static"] for r in reports)


def test_flex_served_f3_ram_records_are_not_promoted_over_h_but_nvfp4_ones_are() -> None:
    # Per codec: record 0/4 in P (hot), 1/5 in H (cold), 2/6 and 3/7 in RAM. The F3 RAM records sit
    # in a flex slot, so a RAM lookup costs 1.7 + (1 - h) * 40.3 < 4.5 for F3 and 42 for NVFP4.
    codecs = [0, 0, 0, 0, 1, 1, 1, 1]
    loc = [P, H, RAM, RAM] * 2
    s = ResidencyState(codecs, loc, [0.0] * 8)
    params = PolicyParams(half_life=1024.0, guard=0.0)
    counts = [100000, 0, 100, 1000, 100000, 0, 100, 1000]
    applied = s.update(counts, params, frozenset({6, 7}))
    assert s.cost(RAM, 0, params) == 42.0
    assert s.cost(RAM, 1, params) == pytest.approx(1.7)  # every RAM lookup was a hit
    assert [(e.kind, e.up, e.down) for e in applied] == [("H-RAM", 3, 1)]
    assert applied[0].gain == pytest.approx((1000 - 0) * (42.0 - 4.5))
    # With one lookup in ten missing, F3 RAM costs 1.7 + 0.1 * 40.3 = 5.73 > 4.5: only then the
    # pair gains, at the reduced weight.
    # With a tenth of the F3 RAM lookups mapped, F3 RAM costs 1.7 + 0.1 * 40.3 = 5.73 > 4.5, so
    # the pair gains again, at the reduced weight.
    s = ResidencyState(codecs, loc, [0.0] * 8)
    counts = [100000, 0, 0, 0, 100000, 0, 900, 100]
    applied = s.update(counts, params, frozenset({6}))
    assert s.cost(RAM, 1, params) == pytest.approx(5.73)
    assert [(e.kind, e.up, e.down) for e in applied] == [("H-RAM", 6, 5)]
    assert applied[0].gain == pytest.approx(900 * (5.73 - 4.5))


def test_a_swap_whose_arriving_record_costs_more_than_the_leaving_one_saves_is_not_planned() -> (
    None
):
    # F3 RAM costs 1.7 + 0.1 * 40.3 = 5.73 in flex-weighted terms against 1.7 in P, but the record
    # that lands in RAM pays 42: 900 * 4.03 - 300 * 40.3 < 0, while NVFP4 (all mapped) gains.
    codecs = [0, 0, 1, 1, 1]
    s = ResidencyState(codecs, [P, RAM, P, RAM, RAM], [0.0] * 5)
    params = PolicyParams(half_life=1024.0, guard=0.0)
    applied = s.update([300, 1000, 300, 900, 100], params, frozenset({3}))
    assert [(e.kind, e.up, e.down) for e in applied] == [("P-RAM", 1, 0)]
    assert applied[0].gain == pytest.approx(1000 * 40.3 - 300 * 40.3)
