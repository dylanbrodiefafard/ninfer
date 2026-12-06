#!/usr/bin/env python3
"""Analyze Flash-Next and DeepSeek numeric telemetry; use python3 -I (stdlib only)."""

import argparse
import collections
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

# Full-C replay milliseconds per batch, paired means from the 2026-11-22 p-less K sweep
# (d611f6fe, RTX 5090 + R9700, 800k NVFP4 KV, long prompts). Do not interpolate missing cells.
HELPER_COSTS = {
    1: {2: 9.08, 3: 9.62, 4: 10.11, 5: 10.44},
    4: {2: 13.23, 3: 14.45, 5: 17.06},
    8: {2: 20.85, 3: 22.35},
    12: {1: 20.30, 2: 25.46, 3: 28.08},
}
START_K = {1: 5, 4: 5, 8: 3, 12: 2}
# Mean of two independent full-extent panel priors (Jeffreys-smoothed per panel).
HELPER_PRIORS = {
    1: {
        2: (0.628, 0.61),
        3: (0.5861, 0.659, 0.654),
        4: (0.5044, 0.6084, 0.7634, 0.7651),
        5: (0.6128, 0.6024, 0.6196, 0.6983, 0.6195),
    },
    4: {
        2: (0.6245, 0.6802),
        3: (0.6002, 0.6507, 0.74),
        5: (0.6145, 0.6672, 0.6352, 0.6765, 0.7432),
    },
    8: {2: (0.6535, 0.7208), 3: (0.619, 0.6783, 0.6838)},
    12: {1: (0.6767,), 2: (0.6518, 0.6867), 3: (0.6159, 0.6706, 0.6829)},
}
SAMPLERS = ("greedy", "p-less", "filtered")
THRESHOLDS = tuple(i / 100 for i in range(0, 100, 2))


# The Engine's largest concurrency (ninfer/types.h kMaximumConcurrency): DeepSeek serves up to 16.
MAX_CONCURRENCY = 16

# Per-card timing and link fields of a "timing" record. replay_ms is always present; the transfer
# fields only from a target that measures them (Flash-Next), the side fields only with a helper.
TIMING_FIELDS = ("replay_ms", "tail_misses", "link_5090_mb")
TRANSFER_FIELDS = TIMING_FIELDS[1:]
HELPER_TIMING_FIELDS = (
    "wait_5090_ms",
    "busy_r9700_ms",
    "wait_r9700_ms",
    "lead_r9700_ms",
    "helper_routes",
    "link_r9700_mb",
)


def validate_timing(row):
    # A record carries every transfer field or none (DeepSeek reports the round time alone).
    transfers = TRANSFER_FIELDS[0] in row
    fields = ("replay_ms",)
    if transfers:
        fields += TRANSFER_FIELDS + (HELPER_TIMING_FIELDS if row["helper"] else ())
    if not (
        row["batch"] > 0
        and 1 <= row["c"] <= MAX_CONCURRENCY
        and 0 <= row["k"] <= 7
        and type(row["helper"]) is bool
        and type(row["split"]) is bool
        and type(row["valid"]) is bool
        and all(math.isfinite(row[f]) and row[f] >= 0 for f in fields)
    ):
        raise ValueError("invalid timing record")


def validate_row(row):
    k, a, n, extent = (row[key] for key in ("k", "accepted", "published", "extent"))
    if not (
        row["id"] > 0
        and row["batch"] > 0
        and 1 <= row["c"] <= MAX_CONCURRENCY
        and type(row["helper"]) is bool
        and type(row["full_walk"]) is bool
        and 0 <= row["sampler"] < len(SAMPLERS)
        and len(row["top1"]) == k
        and 0 <= a <= extent <= k <= 7
        and a <= n <= extent + 1
        and all(math.isfinite(q) and 1 / 16 - 1e-6 <= q <= 1.0 for q in row["top1"])
    ):
        raise ValueError("invalid round record")


def records(paths):
    for file_index, path in enumerate(paths):
        session = 0
        with path.open(encoding="utf-8") as source:
            for line_no, line in enumerate(source, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    row = None
                # An interrupted append can leave one bad line before the next session. A
                # fragment that happens to parse as a JSON scalar or array is not a record either.
                if not isinstance(row, dict):
                    print(
                        f"{path}:{line_no}: skipped malformed record (possibly torn write)",
                        file=sys.stderr,
                    )
                    yield (file_index, session), "gap", {}
                    continue
                if row["type"] == "session":
                    if row["version"] != 1:
                        raise ValueError(f"{path}:{line_no}: unsupported log version")
                    session += 1
                elif not session:
                    raise ValueError(f"{path}:{line_no}: record before session")
                if row["type"] == "round":
                    validate_row(row)
                elif row["type"] == "timing":
                    validate_timing(row)
                yield (file_index, session), row["type"], row


class Hops:
    def __init__(self, k):
        self.reached = [0] * k
        self.passed = [0] * k
        self.rounds = 0
        self.tokens = 0

    def observe(self, a):
        self.rounds += 1
        self.tokens += a + 1
        for h in range(min(a + 1, len(self.reached))):
            self.reached[h] += 1
            self.passed[h] += int(h < a)

    def report(self):
        return {
            "rounds": self.rounds,
            "reached": self.reached,
            "passed": self.passed,
            "conditional": [
                p / r if r else None for p, r in zip(self.passed, self.reached, strict=True)
            ],
        }


class Picker:
    """Campaign v5's expected yield/cost scorer, no probes, only past observations."""

    def __init__(self, costs, start, priors):
        self.costs = costs
        self.priors = priors
        self.vote = start
        self.hops = {k: Hops(k) for k in costs}

    def observe(self, executed, a):
        self.hops[executed].observe(a)

        # Shorter arms borrow the current vote's deviation from its independent prior.
        # No future traffic trains the prior, and no upward probes are allowed.
        def score(k):
            survival, tokens = 1.0, 1.0
            for h in range(k):
                reached, passed = self.hops[k].reached[h], self.hops[k].passed[h]
                prior = self.priors[k][h]
                if k < self.vote:
                    other = self.hops[self.vote]
                    r, p = other.reached[h], other.passed[h]
                    prior = min(
                        0.99, max(0.01, prior + (p - r * self.priors[self.vote][h]) / (r + 16))
                    )
                survival *= (passed + 16 * prior) / (reached + 16)
                tokens += survival
            return tokens / self.costs[k]

        best = max((k for k in self.costs if k <= self.vote), key=score)
        if score(best) > 1.05 * score(self.vote):
            self.vote = best


class Gate:
    def __init__(self, k, costs):
        self.k = k
        self.costs = costs
        self.tokens = 0
        self.columns = 0
        self.batches = 0
        self.cut = [0] * len(THRESHOLDS)
        self.lost = [0] * len(THRESHOLDS)

    def observe(self, batch):
        self.batches += 1
        self.tokens += sum(row["accepted"] + 1 for row in batch)
        self.columns += len(batch) * self.k
        for row in batch:
            prefixes = list(itertools.accumulate(row["top1"], lambda x, y: x * y))
            for t, threshold in enumerate(THRESHOLDS):
                kept = sum(product >= threshold for product in prefixes)
                self.cut[t] += self.k - kept
                self.lost[t] += max(0, row["accepted"] - kept)

    def report(self):
        # Infer a per-batch width slope like the fixed-K campaign; this is an optimistic
        # homogeneous-width price, not a claim that lane masks save dense/attention work.
        slope = (
            statistics.linear_regression(list(self.costs), list(self.costs.values())).slope
            if len(self.costs) > 1
            else None
        )
        points = {}
        for cap in (0.01, 0.02, 0.03, 0.05):
            t = max(i for i, lost in enumerate(self.lost) if lost <= cap * self.tokens)
            saved = self.cut[t] / self.columns
            lost = self.lost[t] / self.tokens
            savings = slope * saved * self.k / self.costs[self.k] if slope is not None else None
            gain = (1 - lost) / (1 - savings) - 1 if savings is not None and savings < 1 else None
            points[cap] = {
                "threshold": THRESHOLDS[t],
                "columns_saved": saved,
                "yield_lost": lost,
                "optimistic_gain": gain,
            }
        return {"batches": self.batches, "loss_caps": points}


class Analysis:
    def __init__(self, costs, starts, priors):
        self.costs = costs
        self.starts = starts
        self.priors = priors
        self.hops = {}
        self.matched = {}
        self.last_batch = 0
        self.missing_batches = 0
        self.gates = {}
        self.pickers = {}
        self.replay = collections.defaultdict(collections.Counter)
        self.requests = collections.Counter()
        self.drops = 0
        self.sessions = 0
        self.malformed = 0
        self.partial = 0
        # Sums of the timing records per (placement, c, k, split), with their batch count.
        self.timing = collections.defaultdict(collections.Counter)

    def handle_batch(self, rows):
        first = rows[0]
        c, k = first["c"], first["k"]
        if first["batch"] <= self.last_batch:
            raise ValueError("nonmonotonic batch id within session")
        gap = first["batch"] - self.last_batch - 1
        if gap:
            self.missing_batches += gap
            self.pickers.clear()
        self.last_batch = first["batch"]
        placement = "helper" if first["helper"] else "primary"
        cell = (placement, c)
        if (
            len(rows) != c
            or len({row["id"] for row in rows}) != c
            or any((row["c"], row["k"], row["helper"]) != (c, k, first["helper"]) for row in rows)
        ):
            self.partial += 1
            self.pickers.clear()
            return
        for row in rows:
            if row["full_walk"] and row["extent"] == k and row["published"] == row["accepted"] + 1:
                key = (*cell, SAMPLERS[row["sampler"]], k)
                if key not in self.hops:
                    self.hops[key] = Hops(k)
                self.hops[key].observe(row["accepted"])
        # A cell change ends this request's contiguous replay segment in the old cell.
        for other, active in self.pickers.items():
            if other != cell:
                for row in rows:
                    active.pop(row["id"], None)
        pickers = self.pickers.setdefault(cell, {})

        def reset_segment():
            for row in rows:
                pickers.pop(row["id"], None)

        if not all(
            row["sampler"] == 1
            and row["full_walk"]
            and row["extent"] == k
            and row["published"] == row["accepted"] + 1
            for row in rows
        ):
            reset_segment()
            return
        costs = self.costs.get(cell, {})
        if k in costs:
            # Score candidates on identical recorded walks, not separate adaptive cohorts.
            key = (*cell, k)
            if key not in self.matched:
                self.matched[key] = {arm: Hops(arm) for arm in costs if arm <= k}
            for arm, hop in self.matched[key].items():
                for row in rows:
                    hop.observe(min(arm, row["accepted"]))
        if k > 0 and k in costs:
            key = (*cell, k)
            if key not in self.gates:
                self.gates[key] = Gate(k, costs)
            self.gates[key].observe(rows)
        start = self.starts.get(cell)
        if start not in costs or k not in costs or cell not in self.priors:
            reset_segment()
            return
        votes = []
        for row in rows:
            if row["id"] not in pickers:
                pickers[row["id"]] = Picker(costs, start, self.priors[cell])
            votes.append(pickers[row["id"]])
        replay = self.replay[cell]
        replay["eligible_batches"] += 1
        # The trace is an observational envelope, not width-specific matched traffic. If the
        # trace is narrower than the vote, there is no evidence for that counterfactual.
        arm = max(p.vote for p in votes)
        if arm > k:
            replay["unobserved_wider_batches"] += 1
            reset_segment()
            return
        replay.update(
            batches=1,
            changed_batches=int(arm != k),
            logged_ms=costs[k],
            v5_ms=costs[arm],
            logged_tokens=sum(row["published"] for row in rows),
        )
        for row, picker in zip(rows, votes, strict=True):
            accepted = min(arm, row["accepted"])
            replay["v5_tokens"] += accepted + 1
            picker.observe(arm, accepted)

    def scan(self, paths):
        def without_drop_markers():
            last_scope, counted = None, 0
            for scope, kind, row in records(paths):
                if kind != "drops":
                    yield scope, kind, row
                    continue
                # Worker flushes and drop markers can fall between rows of an enqueued batch.
                if scope != last_scope:
                    last_scope, counted = scope, 0
                count = max(counted, row["count"])
                self.drops += count - counted
                counted = count

        for (kind, _, _), group in itertools.groupby(
            without_drop_markers(),
            key=lambda entry: (entry[1], entry[0], entry[2].get("batch")),
        ):
            if kind == "round":
                self.handle_batch([row for _, _, row in group])
                continue
            for _, _, row in group:
                if kind == "session":
                    self.sessions += 1
                    self.pickers.clear()
                    self.last_batch = 0
                elif kind == "request":
                    self.requests[SAMPLERS[row["sampler"]]] += 1
                    for pickers in self.pickers.values():
                        pickers.pop(row["id"], None)
                elif kind == "timing":
                    placement = "helper" if row["helper"] else "primary"
                    sums = self.timing[(placement, row["c"], row["k"], row["split"])]
                    # A round whose device stamps were out of order has no per-card times; it
                    # keeps only its counts, apart from the means.
                    if not row["valid"]:
                        sums["invalid_batches"] += 1
                        continue
                    sums["batches"] += 1
                    for field in TIMING_FIELDS + HELPER_TIMING_FIELDS:
                        if field in row:
                            sums[field] += row[field]
                elif kind == "gap":
                    self.malformed += 1
                    self.pickers.clear()
                else:
                    raise ValueError(f"unknown record type: {kind}")

    def report(self):
        cells = {}
        for (placement, c, sampler, k), hops in sorted(self.hops.items()):
            cell = cells.setdefault(f"{placement}/C{c}", {"acceptance": {}})
            cell["acceptance"].setdefault(sampler, {})[k] = hops.report()
        for label, cell in cells.items():
            placement, c_text = label.split("/C")
            key = placement, int(c_text)
            costs = self.costs.get(key, {})
            cohorts = {}
            for (p, c, executed), arms in self.matched.items():
                if (p, c) != key:
                    continue
                scores = {
                    k: 1000 * c * hop.tokens / hop.rounds / costs[k] for k, hop in arms.items()
                }
                cohorts[executed] = {
                    "batches": arms[executed].rounds // c,
                    "tok_s_proxy": scores,
                    "best_fixed_k_proxy": max(scores, key=scores.get),
                    "unscored_wider_arms": sorted(set(costs) - scores.keys()),
                }
            cell["matched_fixed_arm_prefix_proxy_by_logged_k"] = cohorts
            cell["gating_prefix_proxy"] = {
                k: gate.report() for (p, c, k), gate in self.gates.items() if (p, c) == key
            }
            if replay := self.replay.get(key):
                cell["v5_no_exploration_prefix_proxy"] = dict(replay)
                if replay["batches"]:
                    cell["v5_no_exploration_prefix_proxy"]["gain"] = (
                        replay["v5_tokens"]
                        / replay["v5_ms"]
                        / (replay["logged_tokens"] / replay["logged_ms"])
                        - 1
                    )
        for (placement, c, k, split), sums in sorted(self.timing.items()):
            cell = cells.setdefault(f"{placement}/C{c}", {"acceptance": {}})
            n = sums["batches"]
            fields = TIMING_FIELDS + HELPER_TIMING_FIELDS
            means = {f: sums[f] / n for f in fields if f in sums} if n else {}
            cell.setdefault("round_timing_ms", {})[f"K{k}{'-split' if split else ''}"] = {
                "batches": n,
                "invalid_batches": sums["invalid_batches"],
                **means,
            }
        return {
            "sessions": self.sessions,
            "request_summaries": dict(self.requests),
            "reported_drops": self.drops,
            "partial_batches": self.partial,
            "missing_batches": self.missing_batches,
            "malformed_lines": self.malformed,
            "cells": cells,
        }


def latest_route_snapshot(path):
    """Return `path` itself, or for a per-start snapshot directory its newest snapshot.

    Returns None for a directory without snapshots (a server stopped before its first write).

    Snapshot names embed a zero-padded write sequence, so the lexicographic maximum is the last
    cumulative snapshot of that start.
    """
    if not path.is_dir():
        return path
    snapshots = sorted(path.glob("routes-*.json"))
    return snapshots[-1] if snapshots else None


def merge_routes(paths):
    """Sum one cumulative snapshot per serving start, for the offline placement generator.

    Each input is a snapshot file or a per-start snapshot directory (its newest snapshot).
    """
    merged = None
    for given in paths:
        path = latest_route_snapshot(given)
        if path is None:
            print(f"{given}: no snapshot, skipped", file=sys.stderr)
            continue
        with path.open(encoding="utf-8") as source:
            profile = json.load(source)
        matrix = profile["decode_lookups"]
        # The identity fixes the shape: [48][512] for Flash-Next, [40][192] for DeepSeek.
        if (
            profile["version"] != 1
            or not matrix
            or not matrix[0]
            or any(len(layer) != len(matrix[0]) for layer in matrix)
            or any(type(n) is not int or n < 0 for layer in matrix for n in layer)
        ):
            raise ValueError(f"{path}: invalid version-1 decode counts")
        if merged is None:
            merged = profile
            continue
        if (
            profile["identity"] != merged["identity"]
            or profile["codecs"].keys() != merged["codecs"].keys()
        ):
            raise ValueError(f"{path}: incompatible profile identity or codecs")
        for field in ("rounds", "uptime_s", "miss_bytes"):
            merged[field] += profile[field]
        for codec, counts in profile["codecs"].items():
            for field in ("decode_misses", "decode_lookups"):
                merged["codecs"][codec][field] += counts[field]
        for target, source_counts in zip(merged["decode_lookups"], matrix, strict=True):
            for expert, count in enumerate(source_counts):
                target[expert] += count
    if merged is None:
        raise ValueError("no route snapshot to merge")
    lookups = sum(c["decode_lookups"] for c in merged["codecs"].values())
    misses = sum(c["decode_misses"] for c in merged["codecs"].values())
    if not lookups:
        raise ValueError(
            "no routed traffic to merge: collect decode rounds before generating placement"
        )
    merged["hit_rate"] = 1 - misses / lookups
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="report acceptance and measured-cost simulations")
    analyze.add_argument("inputs", nargs="+", type=Path)
    analyze.add_argument(
        "--costs",
        type=Path,
        help="override measured costs with nested JSON "
        "{placement:{C:{start_k:int, batch_ms:{K:ms}, priors:{K:[p,...]}}}}; priors optional. "
        "The built-in costs are Flash-Next's (RTX 5090 with an R9700 helper): pass this for a "
        "DeepSeek-V4.1-Flash log, whose acceptance statistics need no costs",
    )
    routes = commands.add_parser(
        "merge-routes", help="sum the newest snapshot of each start (file or per-start directory)"
    )
    routes.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    paths = [path.resolve() for path in args.inputs]
    if len(paths) != len(set(paths)):
        parser.error("duplicate input paths")
    try:
        if args.command == "merge-routes":
            result = merge_routes(paths)
        else:
            costs = {("helper", c): ks for c, ks in HELPER_COSTS.items()}
            starts = {("helper", c): k for c, k in START_K.items()}
            priors = {("helper", c): p for c, p in HELPER_PRIORS.items()}
            if args.costs:
                data = json.loads(args.costs.read_text(encoding="utf-8"))
                costs, starts, priors = {}, {}, {}
                for placement, cells in data.items():
                    for c, cell in cells.items():
                        key = placement, int(c)
                        arms = {int(k): float(ms) for k, ms in cell["batch_ms"].items()}
                        if cell["start_k"] not in arms or not all(
                            0 <= k <= 7 and math.isfinite(ms) and ms > 0 for k, ms in arms.items()
                        ):
                            raise ValueError(f"{key}: invalid measured costs or initial arm")
                        costs[key], starts[key] = arms, cell["start_k"]
                        if "priors" in cell:
                            prior = {int(k): ps for k, ps in cell["priors"].items()}
                            if prior.keys() != arms.keys() or not all(
                                len(ps) == k and all(0 <= p <= 1 for p in ps)
                                for k, ps in prior.items()
                            ):
                                raise ValueError(f"{key}: invalid hop priors")
                            priors[key] = prior
            analysis = Analysis(costs, starts, priors)
            analysis.scan(paths)
            result = analysis.report()
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
