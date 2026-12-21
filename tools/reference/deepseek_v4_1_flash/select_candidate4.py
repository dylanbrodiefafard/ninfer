"""Join archived 1214 measurements and price three draft mixed-codec selections.

Run from the repository root with Python 3.11 and the converter's NumPy environment.
Reads pack directories, not weight planes; writes numeric products only below private/c4sel.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import itertools
import json
import math
import os
import re
import struct
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash import profiles
from tools.convert.deepseek_v4_1_flash.mixed_decomp import plane_bytes, read_pair_map

P = Path.home() / "ai/deepseek-1214-calib/private"
SCREEN = "c3-screen2-20261219-174450"
MASSIVE = "c3-massive-screen-171204"
BOS = "c2-bos14-162448"
ATTR = "attr-20261219-175116"
BANDS = "c3-tests-20261219-173141"
DONOR_SUPPORT = "max-profile-max-1214-protected-02/worker/support.json"
W0, B, C2 = "03n", "03u4n", "02"
PRECISION = {W0: "step4/precision.json", B: "step4-attempt-3/precision.json"}
CEILING_BYTES = 82_389_196_800
LAYERS, EXPERTS, HIDDEN = 40, 384, 5120
IQ = ("iq1_m", "iq2_xxs", "iq2_xs")
NATIVE = profiles.NATIVE_PAIR
PARTS = ("gate_up", "down")
SIZES = {
    codec: (total * 2 // 3, total // 3)
    for codec, total in zip(
        (*IQ, NATIVE[0]), (7_741_440, 9_123_840, 10_229_760, 18_800_640), strict=True
    )
}
PAIR_BYTES = {
    pair: SIZES[pair[0]][0] + SIZES[pair[1]][1]
    for pair in (*itertools.product(IQ, repeat=2), NATIVE)
}
U4 = {(38, 215): "u38_215", (37, 16): "u37_16", (38, 319): "u38_319", (19, 130): "u19_130"}
# SCREEN2's removal null was dominated by a few off-route identities in these layers.
NULL_TAIL_LAYERS = {19, 36, 37, 38, 39}
PROJECTIONS = {"routed_w1": "gate", "routed_w3": "up", "routed_w2": "down"}
# Damage record, Step 3: measured historical IQ2 clipping on the four protected carriers.
CARRIER_CLIP = {(8, 237): 0.31, (10, 102): 0.22, (10, 278): 0.08, (39, 182): 0.43}
# DIAG-C3-PEAKLINK.md §5: the two legs have in-run full/packed baselines.
A_RECOVERY = {
    "think_close_target": (-0.73, 0.92, 0.72, 0.33),
    "eos_stop_target": (0.32, -0.07, 0.61, 0.22),
    "answer_end_target": (0.23, 0.05, 0.25, 0.00),
    "content0_think_close": (0.25, -1.12, 0.53, 0.31),
    "answer_end_think_close": (0.20, 0.20, 0.18, 0.18),
}


def load(path):
    with path.open() as stream:
        # An undefined recovery (e.g. forced EOS with zero gap) is missing, not zero.
        return json.load(stream, parse_constant=lambda _: None)


def publish(path, writer):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    def write(stream):
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")

    publish(path, write)


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = sorted(set().union(*(row.keys() for row in rows)))

    def write(stream):
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(
            {
                k: json.dumps(v, separators=(",", ":"), allow_nan=False)
                if isinstance(v, (dict, list, tuple))
                else v
                for k, v in row.items()
            }
            for row in rows
        )

    publish(path, write)


def record_key(key):
    return tuple(map(int, key.split(":")))


def record_id(key):
    return f"{key[0]}:{key[1]}"


def pairs_in_order(table):
    return {(layer, source) for layer, row in enumerate(table) for source in row}


def run_path(runs, tag):
    return runs / f"max-max-1214-protected-{tag}"


def freeze(runs, tag):
    root = run_path(runs, tag) / "step1"
    frozen = load(root / "freeze.json")
    keep = frozen["ordered_keep"]
    natives = pairs_in_order(load(root / "native.json"))
    if not natives <= pairs_in_order(keep) or len(keep) != LAYERS:
        raise ValueError(f"invalid frozen inventory: {tag}")
    return frozen, keep, natives


def inventory(runs, tag, frozen, keep, native):
    root = run_path(runs, tag)
    selected = {
        key: NATIVE if key in native else profiles.default_pair(key[0])
        for key in pairs_in_order(keep)
    }
    with Artifact.open(root / "step2/superset.ninfer") as artifact:
        profiles.validate_profile_directory(artifact)
        core = pairs_in_order(profiles.core_keep(artifact))
        for layer in range(LAYERS):
            prefix = profiles.layer_prefix(layer)
            with artifact.payload(prefix + "router/decomp/rows") as raw:
                ids = [entry[0] for entry in struct.iter_unpack("<iii", raw)]
            if ids != sorted(keep[layer]):
                raise ValueError(f"{tag}: artifact active IDs differ at layer {layer}")
            actual_native = profiles.native_ids(artifact, layer, profiles.DECOMP)
            if set(actual_native) != {source for index, source in native if index == layer}:
                raise ValueError(f"{tag}: artifact native IDs differ at layer {layer}")
    if sum(PAIR_BYTES[pair] for pair in selected.values()) != frozen["durable_bytes"]:
        raise ValueError(f"{tag}: durable byte ledger differs from freeze")
    return selected, core


def weight_scan(path, rows):
    """Deduplicate archived scan jobs exactly as gate-tooling e84111b91 (excluding elapsed time)."""
    seen = {}
    jobs = Counter()
    nonrouted = Counter()
    duplicates = 0
    records = set()
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            job = json.loads(line)
            key = tuple(job["job"])
            data = json.dumps({k: v for k, v in job.items() if k != "secs"}, sort_keys=True)
            digest = hashlib.sha256(data.encode()).digest()
            if key in seen:
                if digest != seen[key]:
                    raise ValueError(f"conflicting archived weight-scan job at line {number}")
                duplicates += 1
                continue
            seen[key] = digest
            jobs[job["kind"]] += 1
            for matrix in job.get("recs", []):
                label = matrix["cls"]
                if job["kind"] != "routed":
                    nonrouted[label] += 1
                    continue
                layer, expert = matrix["layer"], matrix["expert"]
                projection = PROJECTIONS[label]
                identity = layer, expert, projection
                if identity in records:
                    raise ValueError("duplicate routed matrix across distinct scan jobs")
                records.add(identity)
                row = rows[layer, expert]
                prefix = f"weight_{projection}_"
                # The archived top entries carry [row, column, source value, R, C].
                top = max(matrix["top"], key=lambda v: max(v[3:5]), default=None)
                row.update(
                    {
                        prefix + "counts_ge_10_16_32_64": matrix["counts"],
                        prefix + "rms": matrix["rms"],
                        prefix + "amax": matrix["amax"],
                        prefix + "max_m": max(top[3:5]) if top else None,
                        prefix + "max_m_coords": top[:2] if top else None,
                        prefix + "retained_coordinates": len(matrix["top"]),
                    }
                )
    if len(records) != LAYERS * EXPERTS * len(PROJECTIONS) or jobs["routed"] != LAYERS:
        raise ValueError("archived weight scan is incomplete")
    return {
        "unique_jobs": dict(jobs),
        "duplicates": duplicates,
        "nonrouted_matrices": dict(nonrouted),
    }


def observe(runs, rows):
    screen = load(P / SCREEN / "screen2.json")
    post = load(P / SCREEN / "screen2-post.json")
    tails = load(P / SCREEN / "screen2-nulltail.json")
    for table, label in ((screen["real"], ""), (screen["bos"], "_bos")):
        for key, data in table.items():
            family, _, identity = key.partition(":")
            layer, expert = record_key(identity)
            obs = dict(data)
            if not label:
                obs["q"] = math.ceil(data["n"] / post["maxlen"][f"{family}:{layer}"])
            rows[layer, expert][f"screen2_{family}{label}"] = obs
    for family, nominations in post["nominations"].items():
        for entry in nominations:
            key = entry["layer"], entry["expert"]
            rows[key][f"screen2_{family}_nomination"] = {"place": entry["place"], "q": entry["q"]}
    for layer, entries in tails.items():
        for expert, *stats in entries:
            rows[int(layer), expert]["screen2_offroute_null_tail"] = stats

    report = (runs.parent / "DIAG-C3-MASSIVE.md").read_text()
    for name in ("A", "B"):
        line = re.search(rf"^SET_{name} = (.+)$", report, re.MULTILINE)[1]
        for key in re.findall(r"(\d+:\d+):MXFP4", line):
            rows[record_key(key)][f"massive_set_{name.lower()}"] = True
    flagged = load(P / MASSIVE / "flags.json")
    for entry in flagged["records"]:
        layer, expert = entry["L"], entry["e"]
        rows[layer, expert]["massive_flag"] = {
            k: v for k, v in entry.items() if k not in {"L", "e"}
        }
        rows[layer, expert]["massive_events"] = len(flagged["evidence"][f"{layer}:{expert}"])
    massive_validation = load(P / MASSIVE / "val-errors.json")
    step0 = load(run_path(runs, W0) / "step0/screen.json")
    for name, table in (
        ("fit_extremes", step0["fit_extremes"]),
        ("diverse_extremes", step0["diverse_extremes"]),
        ("confirmed_super", step0["ablation"]["confirmed_super"]),
    ):
        for key in pairs_in_order(table):
            rows[key][f"step0_{name}"] = True
    for key, error in CARRIER_CLIP.items():
        rows[key]["historical_iq2_max_clip_rel"] = error

    for name, filename in (("c2", "decomp.json"), ("add3", "decomp-add3.json")):
        for entry in load(P / BOS / filename)["layers"]:
            for arm in ("full", "packed"):
                result = entry[arm]
                for route in result["routed"]:
                    rows[entry["layer"], route["expert"]][f"bos_{name}_{arm}"] = {
                        "stream": result["peak_stream"],
                        "channel": result["peak_channel"],
                        "peak_value": result["peak_value"],
                        **{k: v for k, v in route.items() if k != "expert"},
                    }
    for entry in load(P / BANDS / "census-full.json")["flagged_records"]:
        rows[entry["layer"], entry["expert"]]["census_dominance"] = {
            k: entry[k] for k in ("classes", "max_share", "tier")
        }

    attr = load(P / ATTR / "val-case034/attr.json")
    for key, data in attr["units"].items():
        if re.fullmatch(r"\d+:\d+", key):
            rows[record_key(key)]["attr_cal034"] = data
    for entry in load(P / ATTR / "val-case034/report.json")["rows"]:
        if re.fullmatch(r"\d+:\d+", entry["unit"]):
            rows[record_key(entry["unit"])]["attr_cal034_measured"] = entry["meas"]
    for field, filename in (
        ("attr_w0_replay", "holdout-all.json"),
        ("attr_w0_heldout", "holdout-c3half.json"),
    ):
        heldout = load(P / ATTR / "holdout" / filename)
        for key, arm in U4.items():
            rows[key][field] = {
                target: data[arm] for target, data in heldout.items() if arm in data
            }

    incident = load(P / ATTR / "gctxa/holdout-71-81.json")
    rows[38, 215]["attr_w0_g875"] = {
        target: data["u38_215"] for target, data in incident.items() if "u38_215" in data
    }

    # Band and set interventions are context, not per-record marginal gains.
    b2r = load(P / BANDS / "res-b2r.stats.json")
    for (layer, _), row in rows.items():
        band = layer // 10
        row["band_b2r"] = band
        row["band_b2r_heldout_recovery"] = {
            target: data[f"iqb{band}"]["recovery_heldout"] for target, data in b2r.items()
        }
        row["band_a_g875_heldout_recovery"] = {
            target: values[band] for target, values in A_RECOVERY.items()
        }
    return massive_validation


def precision(path):
    """Summarize only threshold failures; this archive does not store passing channel counts."""
    data = load(path)
    channels = defaultdict(lambda: [0, 0, 0.0, 0.0])
    layers = Counter()
    for sweep, layer, _, flat_channel, full, packed in data["sink_outside_tolerance"]:
        if not 0 <= layer < LAYERS or not 0 <= flat_channel < 4 * HIDDEN or abs(full) <= 100:
            raise ValueError(f"invalid 4a sink row in {path.name}")
        error = abs(packed - full) / abs(full)
        stats = channels[sweep, layer, flat_channel]
        stats[0] += 1
        stats[1] += int(full * packed < 0)
        stats[2] += error
        stats[3] = max(stats[3], error)
        layers[layer] += 1
    local = {
        "iq2_vs_source_turn_expert_rmse": {
            (layer, expert): [n, rmse]
            for layer, expert, n, rmse in data["iq2_vs_source_turn_expert_rmse"]
        },
        "outlier_damage": {
            (layer, expert): stats for layer, expert, *stats in data["outlier_damage"]
        },
    }
    totals = {
        "massive_values": data["sink_massive_values"],
        "outside_tolerance": sum(layers.values()),
        "outside_by_layer": dict(sorted(layers.items())),
    }
    return channels, layers, local, totals


def attach_precision(runs, rows, out):
    totals = {}
    observations = []
    for tag, relative in PRECISION.items():
        path = run_path(runs, tag) / relative
        for row in rows.values():
            for key in tuple(row):
                if key.startswith(f"p4a_{tag}_"):
                    del row[key]
        if not path.is_file():
            totals[tag] = {"status": "not published"}
            continue
        channels, layers, local, totals[tag] = precision(path)
        lookup = Counter()
        for (sweep, layer, flat), (count, flips, error_sum, error_max) in sorted(channels.items()):
            stream, channel = divmod(flat, HIDDEN)
            lookup[layer, stream, channel] += count
            observations.append(
                dict(
                    arm=tag,
                    sweep=sweep,
                    layer=layer,
                    stream=stream,
                    channel=channel,
                    failures=count,
                    sign_flips=flips,
                    mean_abs_relative_error=error_sum / count,
                    max_abs_relative_error=error_max,
                )
            )
        for key, row in rows.items():
            layer, _ = key
            prefix = f"p4a_{tag}_"
            row[prefix + "layer_sink_failures_context_only"] = layers[layer]
            if (bos := row.get("bos_c2_full")) is not None:
                if isinstance(bos, str):  # The precision-only refresh reads the record CSV.
                    bos = json.loads(bos)
                row[prefix + "c2_bos_peak_channel_failures_context_only"] = lookup[
                    layer, bos["stream"], bos["channel"]
                ]
            for name, entries in local.items():
                if key in entries:
                    row[prefix + name] = entries[key]
    write_csv(out / "sinks-by-layer-channel.csv", observations)
    return totals


def costs(row, current, core, protected, has_iq_rows):
    current_bytes = PAIR_BYTES[current] if current else 0
    for pair, target_bytes in PAIR_BYTES.items():
        name = f"cost_bytes_{pair[0]}__{pair[1]}"
        row[name] = target_bytes - current_bytes
    row["cost_bytes_inherited"] = (
        PAIR_BYTES[profiles.default_pair(row["layer"])] - current_bytes if core else None
    )
    row["cost_bytes_dropped"] = -current_bytes if current and not protected and not core else None
    row["iq_rows_observed_in_donor"] = has_iq_rows


def record_score(row):
    """Bound proxies to one heuristic unit scale; not a prediction of recovered nats."""
    value = 0.0
    local_signal = False
    codec = row.get("screen2_c2")
    # Do not transfer a c2 codec error onto a row not represented by the same W0 pair.
    if codec and row["c2_pair"] == row["w0_pair"] and codec["k"]:
        n, k = codec["n"], codec["k"]
        served_n, served_k = codec["n_served"], codec["k_served"]
        value += 0.65 * k / (n + 32) + 0.35 * served_k / (served_n + 32)
        if row["screen2_null_tail_layer"]:
            value *= 0.5  # A failed screen is not negative evidence.
        if codec["q"] > 1:
            value *= 0.75
        local_signal = True
    if (bos := row.get("screen2_c2_bos")) and bos["R"] > 5 and row["c2_pair"] == row["w0_pair"]:
        value += 0.08 * min(1, math.log(bos["R"] / 5) / math.log(8))
        local_signal = True
    if (
        (flag := row.get("massive_flag"))
        and flag["c2hit"]
        and flag["st"] == "iq"
        and row["c2_pair"] == row["w0_pair"]
    ):
        value += 0.15 * min(1, flag["worst_c2"])
        local_signal = True
    if (
        (attr := row.get("attr_cal034"))
        and attr["kind"] == "iq"
        and row["c2_pair"] == row["w0_pair"]
    ):
        # W0's held-out successful direction is downward on both decision-row metrics.
        # Contradictory measured signs are not a positive attribution signal.
        est = max(0, -max(attr["est"]))
        actual = row.get("attr_cal034_measured")
        if est and (actual is None or max(actual) < 0):
            value += 0.15 * min(1, est / 10)
            local_signal |= est >= 5
    ordinary, turn = row.get("donor_routes", [0, 0])
    if not local_signal and ordinary + turn == 0:
        return 0.0
    # Low-confidence backfill: broad band evidence plus exposure, with bounded source outliers
    # as a tie-breaker. Exposure alone does not make a record eligible outside the two bands.
    band_prior = (0.65, 1.5, 1.25, 0.7)[row["band_b2r"]]
    if row["band_b2r"] in (1, 2):
        exposure = min(1, math.log1p(ordinary + 4 * turn) / math.log1p(10_000))
        value += 0.03 * exposure
    if value:
        salience = max((row.get(f"weight_{name}_max_m") or 0) for name in PROJECTIONS.values())
        value *= 1 + 0.10 * min(1, salience / 64)
    return band_prior * value


def selections(rows, w0, b, core, protected, margin_bytes):
    """Spend B's measured slack on W0-relative drafts; keep lower-tier decisions nested."""
    current = dict(w0)
    reasons = {}
    for key in sorted(set(w0) | set(b)):
        if key in w0 and key not in b:
            if key in core or key in protected:
                raise ValueError("B funding would drop a protected/core record")
            del current[key]
            reasons[key] = "B funding drop; evaluated only in a bundle"
        elif key in U4:
            if key not in w0:
                if rows[key]["iq_rows_observed_in_donor"]:
                    raise ValueError("revisit native restore with observed IQ calibration rows")
                current[key] = NATIVE
                reasons[key] = "held-out native restore; no observed donor IQ rows"
            else:
                if not rows[key]["iq_rows_observed_in_donor"]:
                    raise ValueError("IQ replacement requires observed donor rows")
                current[key] = (IQ[-1], IQ[-1])
                reasons[key] = "held-out native repair target; max-IQ substitute unmeasured"

    work = []
    scores = {}
    confidence = {}

    def push(key, part, pair):
        codec = pair[part]
        index = IQ.index(codec)
        if index == len(IQ) - 1:
            return
        raised = list(pair)
        raised[part] = IQ[index + 1]
        target = tuple(raised)
        delta = PAIR_BYTES[target] - PAIR_BYTES[pair]
        # No measured per-plane split: give both planes equal prior value. For comparable
        # records this buys more down-plane trials per byte. Diminish the second step.
        benefit = scores[key] * (1.0, 0.4)[index]
        heapq.heappush(work, (-benefit / delta, key, part, codec, target[part], delta))

    for key, pair in sorted(current.items()):
        row = rows[key]
        if key in U4 or pair == NATIVE or not row["iq_rows_observed_in_donor"]:
            continue
        scores[key] = record_score(row)
        row["iq_heuristic_damage"] = scores[key]
        if scores[key] <= 0:
            continue
        direct = (row.get("screen2_c2") or {}).get("k", 0) or (row.get("screen2_c2_bos") or {}).get(
            "R", 0
        ) > 5
        confidence[key] = (
            "screen-informed IQ guess"
            if direct and not row["screen2_null_tail_layer"]
            else "exploratory IQ guess"
        )
        for part in range(len(PARTS)):
            push(key, part, pair)

    w0_bytes = sum(PAIR_BYTES[pair] for pair in w0.values())
    b_bytes = w0_bytes - margin_bytes
    initial_bytes = sum(PAIR_BYTES[pair] for pair in current.values())
    spent = initial_bytes
    if spent > w0_bytes:
        raise ValueError("seed edits do not fit the first tier")
    for tier, increment in (("margin", 0), ("plus1gb", 10**9), ("plus3gb", 3 * 10**9)):
        ceiling = b_bytes + margin_bytes + increment
        deferred = []
        while work:
            priority, key, part, codec, raised, delta = item = heapq.heappop(work)
            if current[key][part] != codec:
                raise ValueError("stale projection-raise step")
            if spent + delta > ceiling:
                deferred.append(item)
                continue
            target = list(current[key])
            target[part] = raised
            current[key] = tuple(target)
            spent += delta
            reasons[key] = confidence[key]
            rows[key][f"last_marginal_score_per_mb_{tier}"] = -priority * 10**6
            push(key, part, current[key])
        for item in deferred:
            heapq.heappush(work, item)

        changes = {
            key: current.get(key)
            for key in sorted(set(current) | set(w0))
            if current.get(key) != w0.get(key)
        }
        if sum(PAIR_BYTES[pair] for pair in current.values()) != spent:
            raise ValueError("incremental pricing disagrees with selected inventory")
        widths = Counter(layer for layer, _ in current)
        if min(widths.values()) < 192 or max(widths.values()) > profiles.DECOMP.max_width:
            raise ValueError("draft selection exceeds router width contract")
        mapping = {}
        counts = Counter()
        for key, pair in changes.items():
            if pair == NATIVE:
                choice = "native"
            elif pair:
                choice = dict(zip(PARTS, pair, strict=True))
            else:
                choice = "dropped"
            mapping[record_id(key)] = choice
            rows[key][f"draft_{tier}"] = choice
            rows[key][f"draft_{tier}_basis"] = reasons[key]
            rows[key][f"draft_{tier}_delta_bytes"] = PAIR_BYTES.get(pair, 0) - PAIR_BYTES.get(
                w0.get(key), 0
            )
            counts[reasons[key]] += 1
        yield (
            tier,
            mapping,
            dict(
                gross_budget_above_b_bytes=margin_bytes + increment,
                ceiling_bytes=ceiling,
                durable_bytes=spent,
                unspent_bytes=ceiling - spent,
                delta_w0_bytes=spent - w0_bytes,
                delta_b_bytes=spent - b_bytes,
                delta_original_campaign_ceiling_bytes=spent - CEILING_BYTES,
                seed_edit_bytes_relative_to_b=initial_bytes - b_bytes,
                selected_native_bytes=sum(pair == NATIVE for pair in current.values())
                * PAIR_BYTES[NATIVE],
                selected_kept_records=len(current),
                max_router_width=max(widths.values()),
                changed_records_by_basis=dict(counts),
            ),
        )


def generate(runs, out):
    for codec in SIZES:
        if tuple(plane_bytes(codec, part) for part in PARTS) != SIZES[codec]:
            raise ValueError(f"candidate 4 specification and geometry disagree: {codec}")
    wf, wk, wn = freeze(runs, W0)
    bf, bk, bn = freeze(runs, B)
    _, ck, cn = freeze(runs, C2)
    w0, core = inventory(runs, W0, wf, wk, wn)
    b, b_core = inventory(runs, B, bf, bk, bn)
    if len(w0) != 9363 or len(wn) != 223 or b_core != core:
        raise ValueError("wrong W0 or B baseline")
    c2_keep = pairs_in_order(ck)
    protected_table = load(run_path(runs, W0) / "step1/protected.json")["kept_experts"]
    protected = pairs_in_order([protected_table[str(layer)] for layer in range(LAYERS)])
    donor = load(P / DONOR_SUPPORT)["ordinary_and_turn_routes"]
    donor_counts = {
        (layer, source): [ordinary, turn]
        for layer, (ids, counts) in enumerate(zip(ck, donor, strict=True))
        for source, ordinary, turn in zip(ids, *counts, strict=True)
    }
    rows = {}
    for key in itertools.product(range(LAYERS), range(EXPERTS)):
        layer, source = key
        c2_pair = NATIVE if key in cn else profiles.default_pair(layer) if key in c2_keep else None
        current = w0.get(key)
        counts = donor_counts.get(key)
        row = rows[key] = dict(
            id=record_id(key),
            layer=layer,
            expert=source,
            cal1_core=key in core,
            w0_protected=key in protected,
            w0_pair=current,
            b_pair=b.get(key),
            c2_pair=c2_pair,
            w0_bytes=PAIR_BYTES[current] if current else 0,
            w0_status="native"
            if current == NATIVE
            else "core_iq"
            if key in core
            else "extra_iq"
            if current
            else "absent",
            w0_placement="5090-only" if current == NATIVE else "any-card" if current else None,
            donor_routes=counts,
            screen2_null_tail_layer=layer in NULL_TAIL_LAYERS,
        )
        costs(
            row,
            current,
            key in core,
            key in protected,
            bool(counts and sum(counts) and key not in cn),
        )
    scan = weight_scan(P / SCREEN / "scan-dense-routed.jsonl", rows)
    massive_validation = observe(runs, rows)
    margin_bytes = wf["durable_bytes"] - bf["durable_bytes"]
    b_changes = {key: b.get(key) for key in set(w0) | set(b) if w0.get(key) != b.get(key)}
    expected = dict.fromkeys(U4, NATIVE)
    receipt = load(run_path(runs, B) / "step2/swap-receipt.json")["changed_records"]
    receipt_keys = {(entry["layer"], entry["expert"]): entry["new"] for entry in receipt}
    if (
        len(b_changes) != 11
        or {key: pair for key, pair in b_changes.items() if pair} != expected
        or receipt_keys != {key: "native" if pair else "dropped" for key, pair in b_changes.items()}
        or (31, 189) not in b_changes
        or margin_bytes != 4_792_320
    ):
        raise ValueError("B-with-margin inventory does not match the archived swap")
    tiers = {}
    for tier, mapping, ledger in selections(rows, w0, b, core, protected, margin_bytes):
        path = out / f"pair-map-{tier}.json"
        write_json(path, mapping)
        if len(read_pair_map(path)) != len(mapping):
            raise ValueError("pair map did not round-trip")
        tiers[tier] = ledger
    result = dict(
        status="DRAFT; not approved for encoding, placement or GPU use",
        w0_durable_bytes=wf["durable_bytes"],
        b_durable_bytes=bf["durable_bytes"],
        b_freed_vs_w0_bytes=margin_bytes,
        original_campaign_ceiling_bytes=CEILING_BYTES,
        weight_scan=scan,
        tiers=tiers,
        massive_set_validation_by_layer_class=massive_validation,
        precision=attach_precision(runs, rows, out),
    )
    write_csv(out / "records.csv", list(rows.values()))
    write_json(out / "ledger.json", result)


def refresh_precision(runs, out):
    with (out / "records.csv").open(newline="") as stream:
        rows = {record_key(row["id"]): row for row in csv.DictReader(stream)}
    ledger = load(out / "ledger.json")
    ledger["precision"] = attach_precision(runs, rows, out)
    write_csv(out / "records.csv", list(rows.values()))
    write_json(out / "ledger.json", ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-c2", type=Path, required=True, help="read-only max-c2 worktree")
    parser.add_argument(
        "--refresh-precision", action="store_true", help="join newly published 4a only"
    )
    args = parser.parse_args()
    os.umask(0o077)
    out = P / "c4sel"
    out.mkdir(mode=0o700, exist_ok=True)
    if out.is_symlink() or out.stat().st_mode & 0o077:
        raise ValueError("c4sel must be a private directory, not a symlink")
    runs = args.max_c2 / "out/tmp-vw/runs"
    if args.refresh_precision:
        refresh_precision(runs, out)
    else:
        generate(runs, out)


if __name__ == "__main__":
    main()
