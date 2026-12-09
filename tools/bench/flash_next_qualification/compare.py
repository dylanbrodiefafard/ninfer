#!/usr/bin/env python3
"""Flash-Next qualification: exact token diffs and paired speculation telemetry."""

import argparse
import json
import re
import struct
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, median

OPS = ("bf16_projection", "hyper_connection", "fp8_mixer_out", "moe_route")
CELLS = {"off": (1, 4, 8, 12), "on": (1, 2, 4)}
GENRES = ("prose", "code")
MAX_EXCLUDED_BATCH_SHARE = 0.05
MIN_FULL_C_TOKENS = 64
MIN_FULL_C_SHARE = 0.5
MAX_REPEAT_SPREAD = 0.05


def panel_requests(c):
    return 16 if c <= 2 else 4 * c


def emit(**row):
    print(json.dumps(row, sort_keys=True), flush=True)


def greedy(root):
    def tokens(build, spec, c):
        raw = (root / build / spec / f"tokens_c{c}.i32").read_bytes()
        if len(raw) != c * 256 * 4:
            raise ValueError(f"unexpected output length: {build}/{spec}/C{c}")
        return struct.unpack(f"<{c * 256}i", raw)

    unresolved = False
    for spec in ("plain", "k3"):
        for c in (1, 4):
            base, branch = (tokens(build, spec, c) for build in ("qwen4m-base", "qwen4m"))
            for row in range(c):
                start = row * 256
                result = {"spec": spec, "concurrency": c, "prompt": row}
                for i in range(start, start + 256):
                    if base[i] == branch[i]:
                        continue
                    restores = []
                    for op in OPS:
                        variant = f"qwen4m-no-{op}"
                        if (root / variant / spec / f"tokens_c{c}.i32").exists() and (
                            tokens(variant, spec, c)[start : i + 1] == base[start : i + 1]
                        ):
                            restores.append(op)
                    result.update(
                        first_token=i - start,
                        base=base[i],
                        branch=branch[i],
                        single_op_restores_prefix=restores,
                    )
                    result["status"] = "needs route proof" if len(restores) == 1 else "unexplained"
                    unresolved = True
                    break
                else:
                    result["status"] = "identical"
                emit(**result)
    return int(unresolved)


def rows(path):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    # The log closes with a drops row even when its count is zero.
    if any(row["type"] == "drops" and row["count"] != 0 for row in data):
        raise ValueError(f"telemetry dropped records: {path}")
    return data


def batch_telemetry(data, path):
    rounds = defaultdict(list)
    times = {}
    for r in data:
        if r["type"] == "round":
            rounds[r["batch"]].append(r)
        elif r["type"] == "timing":
            batch = r["batch"]
            if batch in times:
                raise ValueError(f"{path}: duplicate timing for batch {batch}")
            times[batch] = r
    return rounds, times


def valid_batch(t, rounds):
    return (
        t["valid"]
        and isfinite(t["replay_ms"])
        and t["replay_ms"] > 0
        and len(rounds) == len({r["id"] for r in rounds}) == t["c"]
        and all((r["c"], r["k"]) == (t["c"], t["k"]) for r in rounds)
    )


def wave_exposure(requests, full, planned_waves):
    members = defaultdict(list)
    for r in requests:
        wave = r["wave"]
        if wave not in range(planned_waves):
            raise ValueError(f"unexpected wave {wave} in aggregate")
        members[wave].append(r)
    full_tokens = Counter()
    for r in full:
        full_tokens[r["id"]] += r["published"]
    return [
        dict(
            wave=wave,
            requests=len(members[wave]),
            min_full_c_tokens=min((full_tokens[r["id"]] for r in members[wave]), default=0),
            min_full_c_share=min(
                (full_tokens[r["id"]] / max(1, r["output_tokens"]) for r in members[wave]),
                default=0,
            ),
        )
        for wave in range(planned_waves)
    ]


def timing(path, c, genre, *, planned_waves=None):
    data = rows(path)
    requests = [r for r in data if r["type"] == "request"]
    ids = {r["id"] for r in requests}
    if not ids or len(ids) != len(requests) or any(r["outcome"] != 0 for r in requests):
        raise ValueError(f"{path}: missing, duplicate or unsuccessful requests")
    batches, times = batch_telemetry(data, path)
    if any(r["id"] not in ids for batch in batches.values() for r in batch):
        raise ValueError(f"{path}: round for unknown request")
    full_ids = {i for i, batch in batches.items() if any(r["c"] == c for r in batch)} | {
        i for i, t in times.items() if t["c"] == c
    }
    valid = {i: t for i, t in times.items() if valid_batch(t, batches.get(i, []))}
    full_times = {i: t for i, t in valid.items() if t["c"] == c}
    full = [r for i in full_times for r in batches[i]]
    all_rounds = [r for batch in batches.values() for r in batch]
    excluded = len(full_ids) - len(full_times)
    excluded_share = excluded / len(full_ids) if full_ids else 1.0
    exposure = wave_exposure(requests, full, planned_waves) if planned_waves is not None else []
    sufficient = all(
        w["requests"] == c
        and w["min_full_c_tokens"] >= MIN_FULL_C_TOKENS
        and w["min_full_c_share"] >= MIN_FULL_C_SHARE
        for w in exposure
    )
    per_arm = {}
    for k in sorted({t["k"] for t in full_times.values()}):
        trials = [r for r in full if r["k"] == k and r["extent"] == k and k > 0 and r["full_walk"]]
        arm_times = [t for t in full_times.values() if t["k"] == k]
        per_arm[k] = dict(
            full_walk_rows=len(trials),
            accepted_per_row=mean(r["accepted"] for r in trials) if trials else None,
            median_tail_misses=median(t["tail_misses"] for t in arm_times),
            median_device_ms=median(t["replay_ms"] for t in arm_times),
        )

    def rate(selected):
        if not selected:
            return None
        return sum(r["published"] for i in selected for r in batches[i]) / sum(
            t["replay_ms"] for t in selected.values()
        )

    return dict(
        genre=genre,
        concurrency=c,
        requests=len(requests),
        published_per_device_ms=rate(full_times),
        all_published_per_device_ms=rate(valid),
        per_arm=per_arm,
        explored_batches=sum(t.get("explored", False) for t in full_times.values()),
        time_sources=Counter(t.get("time_source", "fx1") for t in full_times.values()),
        valid_full_batch_times=len(full_times),
        excluded_full_batches=excluded,
        excluded_full_batch_share=excluded_share,
        wave_exposure=exposure,
        sufficient_full_c_exposure=sufficient,
        comparable=bool(full_times) and excluded_share <= MAX_EXCLUDED_BATCH_SHARE and sufficient,
        full_accepted=mean(r["accepted"] for r in full) if full else None,
        all_accepted=mean(r["accepted"] for r in all_rounds) if all_rounds else None,
        all_published=mean(r["published"] for r in all_rounds) if all_rounds else None,
        arm_rows=Counter(r["k"] for r in full),
    )


def speed(root):
    mode = root.name.rsplit("-", 1)[-1]
    if mode not in CELLS:
        raise ValueError(f"{root}: expected a panel name ending in -off or -on")
    failed = False
    for c in CELLS[mode]:
        for genre in GENRES:
            name = f"c{c}-{genre}.spec.jsonl"
            data = {
                arm: timing(root / arm / name, c, genre, planned_waves=panel_requests(c) // c)
                for arm in ("A1", "B1", "B2", "A2")
            }
            if any(not s["comparable"] or not s["published_per_device_ms"] for s in data.values()):
                emit(
                    cell=name,
                    sessions=data,
                    status="inconclusive",
                    reason="insufficient or invalid full-C telemetry",
                    max_excluded_full_batch_share=MAX_EXCLUDED_BATCH_SHARE,
                    min_full_c_tokens=MIN_FULL_C_TOKENS,
                    min_full_c_share=MIN_FULL_C_SHARE,
                )
                failed = True
                continue
            a1, b1, b2, a2 = (data[k]["published_per_device_ms"] for k in ("A1", "B1", "B2", "A2"))
            spread = max(abs(a2 - a1) / mean((a1, a2)), abs(b2 - b1) / mean((b1, b2)))
            pairs = [b1 / a1 - 1, b2 / a2 - 1]
            regression = all(x < -spread for x in pairs)
            status = "comparable"
            reason = None
            if regression:
                status = "regression"
                reason = "both paired losses exceed repeat spread"
            elif spread > MAX_REPEAT_SPREAD:
                status = "inconclusive"
                reason = "excessive repeat spread"
            elif all(x < 0 for x in pairs):
                status = "inconclusive"
                reason = "both pairs lose but not beyond repeat spread"
            emit(
                cell=name,
                sessions=data,
                status=status,
                reason=reason,
                branch_rate_delta_pct=100 * (mean((b1, b2)) / mean((a1, a2)) - 1),
                pair_rate_delta_pct=[100 * x for x in pairs],
                repeat_spread_pct=100 * spread,
                consistent_regression=regression,
            )
            failed |= status != "comparable"
    return int(failed)


def tap(root):
    pair = []
    for variant in ("stream-mean", "next-mixer-read"):
        data = []
        for i in range(6):
            stem = root / variant / f"chat{i}"
            output = json.loads(stem.with_suffix(".json").read_text())[0]
            log = rows(stem.with_suffix(".spec.jsonl"))
            rnd = [r for r in log if r["type"] == "round"]
            if not rnd or not any(r["k"] == 3 and r["extent"] for r in rnd):
                raise ValueError(f"{stem}: no K3 trials")
            data.append(
                (output["message"], output["finish"], sum(r["accepted"] for r in rnd), len(rnd))
            )
        pair.append(data)
    for i, (a, b) in enumerate(zip(*pair, strict=True)):
        emit(
            prompt=i,
            text_identical=a[:2] == b[:2],
            stream_mean_accepted=a[2] / a[3],
            next_mixer_read_accepted=b[2] / b[3],
            rounds=[a[3], b[3]],
        )
    equivalent = all(a[:2] == b[:2] for a, b in zip(*pair, strict=True))
    emit(
        identical=equivalent,
        pooled_accepted=[sum(x[2] for x in d) / sum(x[3] for x in d) for d in pair],
    )
    return int(not equivalent)


def memory(root):
    def record(which, c):
        selected = [
            line
            for line in (root / which / f"c{c}.serve.log").read_text().splitlines()
            if "KV capacity " in line
        ]
        if len(selected) != 1:
            raise ValueError(f"{which}/C{c}: expected one KV capacity line")
        ref = selected[0].split("KV capacity ", 1)[1]
        named = r"\b(resolved|pages|expert-cache|graphs|free-after-startup)=(.*?)(?= \S+=|$)"
        return {**dict(re.findall(named, ref)), "raw": ref}

    failed = False
    for c in (1, 8, 12):
        a, b = (record(which, c) for which in ("qwen4m-base", "qwen4m"))
        same = all(
            key in a and a[key] == b.get(key) for key in ("resolved", "pages", "expert-cache")
        )
        emit(concurrency=c, base=a, branch=b, same_pool_and_expert_cache=same)
        failed |= not same
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("greedy", "speed", "tap", "memory"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    return {"greedy": greedy, "speed": speed, "tap": tap, "memory": memory}[args.mode](args.root)


if __name__ == "__main__":
    raise SystemExit(main())
