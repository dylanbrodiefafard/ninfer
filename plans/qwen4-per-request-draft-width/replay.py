"""Offline replay for plans/qwen4-per-request-draft-width.md.

Compares per-request draft widths with packed verification against one batch-wide width, over the
speculation logs collect.sh writes. A round costs f(C, total verify tokens), interpolated in total
tokens between the measured uniform arms K1..K7 at that C (median replay_ms). Per-row acceptance
comes from the fixed-K7 logs; the accepted length at K < 7 is min(a, K) (chain drafting with a
causal drafter).

Usage: replay.py DATA_DIR (collect.sh's OUT_DIR).
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Rounds skipped at the start of every log: the batch is still filling.
SKIP = 16
# Discount of the per-row survival estimate, per round.
DISCOUNT = 1.0 - 1.0 / 32
# Prior survival P(a >= j) for hops j = 0..7, weighted as two observations.
PRIOR = [1.0, 0.8, 0.65, 0.5, 0.4, 0.3, 0.25, 0.2]
PRIOR_WEIGHT = 2.0
SETS = ("prose", "code")
BATCHES = (4, 8)
ARMS = range(1, 8)


def load(path):
    rounds, times = defaultdict(list), []
    with open(path) as log:
        for line in log:
            record = json.loads(line)
            if record["type"] == "round":
                rounds[record["id"]].append((record["batch"], record["accepted"]))
            elif record["type"] == "timing" and record["valid"]:
                times.append((record["batch"], record["replay_ms"]))
    return rounds, times


def round_costs(data):
    cost = {}
    for content in SETS:
        for batch in BATCHES:
            for k in ARMS:
                _, times = load(data / f"{content}_k{k}" / f"c{batch}" / "speculation.jsonl")
                cost[content, batch, k] = statistics.median(ms for b, ms in times if b > SKIP)
    return cost


def cost_table(cost, batch):
    """Round milliseconds by arm, averaged over content."""
    return {k: (cost["prose", batch, k] + cost["code", batch, k]) / 2 for k in ARMS}


def round_ms(batch, tokens, table):
    """Round time at `tokens` verify tokens, interpolated between the uniform arms."""
    points = sorted((batch * (k + 1), ms) for k, ms in table.items())
    # The first segment whose upper end covers `tokens`; the end segments extrapolate.
    segment = next(
        (i for i in range(len(points) - 1) if tokens <= points[i + 1][0]), len(points) - 2
    )
    (x0, y0), (x1, y1) = points[segment], points[segment + 1]
    return y0 + (y1 - y0) * (tokens - x0) / (x1 - x0)


def accepted_rows(data, content, batch):
    rounds, _ = load(data / f"{content}_k7" / f"c{batch}" / "speculation.jsonl")
    rows = []
    for _, sequence in sorted(rounds.items()):
        sequence.sort()
        rows.append([accepted for b, accepted in sequence if b > SKIP])
    return rows


def simulate(rows, batch, table):
    n = min(len(row) for row in rows)
    result = {}
    for k in ARMS:
        tokens = sum(min(row[i], k) + 1 for row in rows for i in range(n))
        result[f"fixed K{k}"] = tokens / (n * round_ms(batch, batch * (k + 1), table))

    weights = [PRIOR_WEIGHT] * len(rows)
    survival = [[p * PRIOR_WEIGHT for p in PRIOR] for _ in rows]
    pooled_weight = PRIOR_WEIGHT
    pooled = [p * PRIOR_WEIGHT for p in PRIOR]
    totals = {name: [0.0, 0.0] for name in ("per-row", "pooled", "clairvoyant")}

    def add(name, tokens, ms):
        totals[name][0] += tokens
        totals[name][1] += ms

    for t in range(n):
        accepted = [row[t] for row in rows]
        # Per-row picker: grant hops in order of marginal survival; keep the best tokens/ms.
        candidates = sorted(
            ((survival[i][j] / weights[i], i) for i in range(len(rows)) for j in range(1, 8)),
            reverse=True,
        )
        best_rate, best_widths = batch / round_ms(batch, batch, table), [0] * len(rows)
        widths, expected = [0] * len(rows), float(batch)
        for probability, i in candidates:
            widths[i] += 1
            expected += probability
            rate = expected / round_ms(batch, batch + sum(widths), table)
            if rate > best_rate:
                best_rate, best_widths = rate, widths.copy()
        add(
            "per-row",
            sum(min(accepted[i], best_widths[i]) + 1 for i in range(len(rows))),
            round_ms(batch, batch + sum(best_widths), table),
        )

        # Pooled picker: one batch-wide width from the same estimator over all rows.
        mean_survival = [p / pooled_weight for p in pooled]
        width = max(
            range(8),
            key=lambda k: (
                batch
                * (1 + sum(mean_survival[1 : k + 1]))
                / round_ms(batch, batch * (k + 1), table)
            ),
        )
        add(
            "pooled",
            sum(min(a, width) + 1 for a in accepted),
            round_ms(batch, batch * (width + 1), table),
        )

        # Clairvoyant bound: each row drafts exactly what it will accept.
        add(
            "clairvoyant",
            sum(a + 1 for a in accepted),
            round_ms(batch, batch + sum(accepted), table),
        )

        for i, a in enumerate(accepted):
            weights[i] = weights[i] * DISCOUNT + 1
            for j in range(1, 8):
                survival[i][j] = survival[i][j] * DISCOUNT + (1.0 if a >= j else 0.0)
        pooled_weight = pooled_weight * DISCOUNT + batch
        for j in range(1, 8):
            pooled[j] = pooled[j] * DISCOUNT + sum(1.0 for a in accepted if a >= j)

    result["pooled picker"] = totals["pooled"][0] / totals["pooled"][1]
    result["per-row picker"] = totals["per-row"][0] / totals["per-row"][1]
    result["clairvoyant bound"] = totals["clairvoyant"][0] / totals["clairvoyant"][1]
    return n, result


def main():
    data = Path(sys.argv[1])
    cost = round_costs(data)
    for batch in BATCHES:
        table = cost_table(cost, batch)
        print(f"C{batch} round ms by K:", {k: round(ms, 2) for k, ms in table.items()})
        prose, code = accepted_rows(data, "prose", batch), accepted_rows(data, "code", batch)
        mixed = prose[: batch // 2] + code[: batch // 2]
        for name, rows in (("prose", prose), ("code", code), ("mixed", mixed)):
            n, result = simulate(rows, batch, table)
            best_fixed = max(rate for arm, rate in result.items() if arm.startswith("fixed"))
            pickers = "  ".join(
                f"{arm}={rate * 1000:.0f}"
                for arm, rate in result.items()
                if not arm.startswith("fixed")
            )
            per_row = result["per-row picker"]
            print(
                f"  C{batch} {name:5s} rounds={n} best fixed={best_fixed * 1000:.0f} tok/s  {pickers}  "
                f"per-row/best-fixed={per_row / best_fixed - 1:+.1%}  "
                f"per-row/pooled={per_row / result['pooled picker'] - 1:+.1%}"
            )


if __name__ == "__main__":
    main()
