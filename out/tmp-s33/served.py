"""S33 loopback serving cells and telemetry summaries. No production inputs."""

import argparse
import collections
import concurrent.futures
import json
import os
import runpy
import statistics
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ab = runpy.run_path(str(HERE.parent / "tmp-placement-ab" / "run_ab.py"))
http, fit, corpus = (ab[name] for name in ("http", "fit", "corpus"))
MODEL = os.environ.get("S33_MODEL_ID", "deepseek-v4.1-flash")
http.__globals__["MODEL"] = MODEL


def chat(system, user, seed, budget, **options):
    return http(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "seed": seed,
            "temperature": 1.0,
            "enable_thinking": True,
            "max_completion_tokens": budget,
            "ninfer": {"cache_write": False},
            **options,
        },
    )


def smoke():
    system = "Answer concisely and exactly. " + corpus("code", lines=96)
    for i, question in enumerate(("What is 7 times 6?", "What is 44 minus 2?", "What is 84 / 2?")):
        answer = chat(
            system,
            question + ' Respond as a JSON object with integer key "answer".',
            8_000 + i,
            192,
            enable_thinking=False,
            temperature=0,
            ninfer={"cache_write": True},
            response_format={"type": "json_object"},
        )
        if json.loads(answer["choices"][0]["message"]["content"])["answer"] != 42:
            raise RuntimeError(f"structured smoke {i} failed")
    tool = {
        "type": "function",
        "function": {
            "name": "record_value",
            "strict": True,
            "description": "Records the specified integer value.",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
    }
    for i in range(3):
        value = 63 + i
        result = chat(
            system,
            f"Call record_value with the integer {value}, and no explanation.",
            8_003 + i,
            192,
            enable_thinking=False,
            temperature=0,
            tools=[tool],
            tool_choice="required",
            ninfer={"cache_write": True},
        )
        calls = result["choices"][0]["message"]["tool_calls"]
        if (
            len(calls) != 1
            or calls[0]["function"]["name"] != "record_value"
            or json.loads(calls[0]["function"]["arguments"]) != {"value": value}
        ):
            raise RuntimeError(f"native DSML tool smoke {i} failed")

    # Six waves of four tool conversations, with a real rendered tool result and held state.
    for wave in range(6):
        barrier = threading.Barrier(4)

        def turn(row, *, wave=wave, barrier=barrier):
            value = 1000 + 4 * wave + row
            seed = 8100 + 2 * (value - 1000)
            user = (
                f"Record the integer {value} with the tool. After it returns, report that integer."
            )
            history = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            options = dict(
                enable_thinking=False, temperature=0, tools=[tool], ninfer={"cache_write": True}
            )
            barrier.wait(timeout=60)
            call = chat(system, user, seed, 192, tool_choice="required", **options)
            calls = call["choices"][0]["message"]["tool_calls"]
            if (
                len(calls) != 1
                or calls[0]["function"]["name"] != "record_value"
                or json.loads(calls[0]["function"]["arguments"]) != {"value": value}
            ):
                raise RuntimeError(f"C4 tool call for {value} failed")
            history.extend(
                [
                    {"role": "assistant", "content": "", "tool_calls": calls},
                    {
                        "role": "tool",
                        "tool_call_id": calls[0]["id"],
                        "content": f"Recorded integer {value}.",
                    },
                ]
            )
            barrier.wait(timeout=60)
            answer = chat(
                system, user, seed + 1, 192, messages=history, tool_choice="auto", **options
            )
            choice = answer["choices"][0]
            message = choice["message"]
            if (
                choice["finish_reason"] != "stop"
                or message.get("tool_calls")
                or str(value) not in (message["content"] or "")
            ):
                raise RuntimeError(
                    f"C4 follow-up did not answer {value} in text without a tool call"
                )

        with concurrent.futures.ThreadPoolExecutor(4) as workers:
            list(workers.map(turn, range(4)))


def drive(work, reverse):
    ab["checked_placement"]((work / "server.log").read_text().splitlines(), "B")
    system = "Complete the requested Python tests. Provide detailed code, one test per case."
    end = "\nContinue with at least 120 separate tests in this exact style."
    texts = {}
    for target in (2048, 16384, 65536):

        def count(user):
            return ab["token_count"](system, user + end)

        texts[target] = fit(corpus("code", first=target), target, count) + end
    # No cache writers before the speed cells; warm compute/Engram without warming prefixes.
    chat(system, texts[2048], 9000, 32)
    order = [(t, 1, 1) for t in (2048, 16384, 65536)] + [(2048, 1, 1024), (2048, 8, 768)]
    if reverse:
        order.reverse()
    cells = []
    for target, concurrency, budget in order:
        base = 10000 + len(cells) * 16
        barrier = threading.Barrier(concurrency)

        def submit(row, *, barrier=barrier, target=target, base=base, budget=budget):
            barrier.wait(timeout=15)
            result = chat(system, texts[target], base + row, budget)
            return {
                "seed": base + row,
                **result["usage"],
                "finish_reason": result["choices"][0]["finish_reason"],
            }

        with concurrent.futures.ThreadPoolExecutor(concurrency) as workers:
            requests = list(workers.map(submit, range(concurrency)))
        cells.append({"target": target, "c": concurrency, "budget": budget, "requests": requests})
    smoke()
    (work / "cells.json").write_text(json.dumps(cells))


def summary(work, mode):
    placement = ab["checked_placement"]((work / "server.log").read_text().splitlines(), "B")
    requests = ab["read_jsonl"](work / "requests.jsonl")
    done = {r["request"]["sampling"]["seed"]: r for r in requests if r["event"] == "request_done"}
    spec = ab["read_jsonl"](work / "speculation.jsonl")
    if (
        sum(r["type"] == "session" for r in spec) != 1
        or spec[-1]["type"] != "drops"
        or any(r["type"] == "drops" and r["count"] for r in spec)
    ):
        raise RuntimeError("need one complete, drop-free speculation run")
    # Exclude startup warmup, our explicit warmup, and the smoke suite. Requests are sequential
    # by cell, although rows within each burst can finish in any order.
    completed = sorted((r for r in spec if r["type"] == "request"), key=lambda r: r["id"])
    if completed[0]["prompt_tokens"] < 64:
        completed.pop(0)
    completed.pop(0)
    timing = {r["batch"]: r for r in spec if r["type"] == "timing"}
    rounds = collections.defaultdict(list)
    for row in spec:
        if row["type"] == "round":
            rounds[row["batch"]].append(row)
    if rounds.keys() != timing.keys():
        raise RuntimeError("missing Engine round timings")
    cells = json.loads((work / "cells.json").read_text())
    if len(completed) != sum(cell["c"] for cell in cells) + 6 + 48:
        raise RuntimeError("unexpected Engine requests in S33 measurement")
    rows = []
    for cell in cells:
        group, completed = completed[: cell["c"]], completed[cell["c"] :]
        if collections.Counter((r["prompt_tokens"], r["output_tokens"]) for r in group) != (
            collections.Counter(
                (r["prompt_tokens"], r["completion_tokens"]) for r in cell["requests"]
            )
        ):
            raise RuntimeError("HTTP/Engine token totals do not match")
        ids = {r["id"] for r in group}
        reqs = []
        for req in cell["requests"]:
            rec = done[req["seed"]]
            result, time = rec["result"], rec["timings_seconds"]
            tokens = result["computed_prefill_tokens"]
            if (
                result["prefix_cache_hit_tokens"]
                or rec["recovery"]["attempts"]
                or abs(tokens - cell["target"]) > 64
            ):
                raise RuntimeError("not the intended cold prompt")
            phases = rec["prefill_phases_seconds"]
            if not phases["helper_wait"] or (
                mode == "replay" and (not phases["encoder"] or not phases["tail"])
            ):
                raise RuntimeError("not an actual pair forward in the selected prefill mode")
            if mode == "full" and (
                not phases["full_forward"] or phases["encoder"] or phases["tail"]
            ):
                raise RuntimeError("the full arm was not full prefill")
            reqs.append(
                {
                    "seed": req["seed"],
                    "tokens": tokens,
                    "ttft": time["ttft"],
                    "queued": time["queued"],
                    "prefill_tok_s": tokens / time["prefill"],
                    "output_tokens": req["completion_tokens"],
                    "phases": rec["prefill_phases_seconds"],
                }
            )
        same_c = collections.defaultdict(list)
        k_histogram = collections.Counter()
        for batch, values in rounds.items():
            if not any(row["id"] in ids for row in values):
                continue
            t = timing[batch]
            if any(row["id"] not in ids for row in values) or not t["helper"] or not t["valid"]:
                raise RuntimeError("unmatched or invalid helper decode round")
            k_histogram[f"{t['c']}/{t['k']}"] += 1
            if t["c"] == cell["c"]:
                same_c[t["k"]].append((t["replay_ms"], sum(row["published"] for row in values)))
        matched = {}
        for k, samples in same_c.items():
            ms, output = zip(*samples, strict=True)
            matched[k] = {
                "count": len(samples),
                "median_round_ms": statistics.median(ms),
                "tokens_per_round": statistics.mean(output),
                "decode_tok_s": 1000 * sum(output) / sum(ms),
            }
        rows.append(
            {
                "target": cell["target"],
                "c": cell["c"],
                "budget": cell["budget"],
                "requests": reqs,
                "by_matched_k": matched,
                "k_histogram_by_concurrency": k_histogram,
            }
        )
    # These smokes use the same system and tool definition as the C4 conversations.
    system_prefix, confirmed = (
        done[seed]["result"]["system_prompt_cache_hit_tokens"] for seed in (8004, 8005)
    )
    if system_prefix < 128 or confirmed != system_prefix:
        raise RuntimeError("DSML smokes did not restore the same system prefix")
    for seed in range(8101, 8148, 2):
        result = done[seed]["result"]
        reused = result["prefix_cache_hit_tokens"]
        if (
            result["reuse_source"] != "vram_resident"
            or result["prefix_reuse_path"] not in ("append_frontier", "restore_turn_checkpoint")
            or reused <= system_prefix
            or reused < done[seed - 1]["result"]["prompt_tokens"] - 1
        ):
            raise RuntimeError(f"DSML follow-up {seed} did not reuse its held turn")
    smoke_ids = {r["id"] for r in completed[6:]}
    if not any(
        timing[batch]["c"] == 4
        and timing[batch]["helper"]
        and timing[batch]["valid"]
        and all(row["id"] in smoke_ids for row in values)
        for batch, values in rounds.items()
    ):
        raise RuntimeError("no verified C4 tool-smoke round")
    print(
        json.dumps(
            {"owner_map": placement["map"], "cells": rows, "tool_conversations": 24}, indent=2
        )
    )


def checkpoint_speed(work):
    ab["checked_placement"]((work / "server.log").read_text().splitlines(), "B")
    system = "Complete the requested Python tests."
    rows = []
    for i in range(6):
        end = f"\nContinue the module {i} tests with many additional cases."
        user = (
            fit(
                corpus("code", first=16384 * i),
                16384,
                lambda user, end=end: ab["token_count"](system, user + end),
            )
            + end
        )
        # Cache-writing, then regenerate the same prompt after four new tokens have advanced
        # the frontier. The repeat must use the P-1 checkpoint rather than a prefix cold miss.
        options = dict(enable_thinking=False, temperature=0, ninfer={"cache_write": True})
        first = chat(system, user, 11000 + i, 4, **options)
        repeat = chat(system, user, 11000 + i, 4, **options)
        usage, reused = (result["usage"] for result in (first, repeat))
        base = usage["prompt_tokens_details"]
        hit = reused["prompt_tokens_details"]
        if (
            abs(usage["prompt_tokens"] - 16384) > 64
            or usage["completion_tokens"] != 4
            or reused["completion_tokens"] != 4
            or base["cached_tokens"] != 0
            or hit["cached_tokens"] != usage["prompt_tokens"] - 1
            or hit["ninfer"]["prefix_reuse_path"] != "restore_turn_checkpoint"
        ):
            raise RuntimeError("full-path comparison did not exercise cold capture and rewind")
        # TTFT spans acceptance and checkpoint settlement without enabling phase timing.
        capture_ms, rewind_ms = (details["ninfer"]["ttft_ms"] for details in (base, hit))
        if min(capture_ms, rewind_ms) <= 0:
            raise RuntimeError("missing full-path TTFT")
        if i:  # Same warmup and matched inputs on both sides.
            rows.append(
                {
                    "tokens": usage["prompt_tokens"],
                    "capture_ms": capture_ms,
                    "rewind_ms": rewind_ms,
                }
            )
    print(json.dumps(rows, indent=2))


def compare_full(work):
    base, full = (
        json.loads((work / f"{arm}-checkpoint.json").read_text()) for arm in ("base", "s33")
    )
    if len(base) != 5 or [row["tokens"] for row in base] != [row["tokens"] for row in full]:
        raise RuntimeError("mismatched full-path inputs")
    ratios = {
        field: statistics.median(b[field] / a[field] for a, b in zip(base, full, strict=True))
        for field in ("capture_ms", "rewind_ms")
    }
    print(json.dumps(ratios, indent=2))
    if any(ratio > 1.05 for ratio in ratios.values()):
        raise RuntimeError("uninstrumented S33 full-path median slowed by more than 5%")


def histogram_distance(a, b):
    """Total variation over all bins, including K arms seen in only one run."""
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a.get(k, 0) / na - b.get(k, 0) / nb) for k in a.keys() | b.keys())


def compare_served(work):
    comparisons = []
    inconclusive = []
    for repeat in (1, 2):
        full, replay = (
            json.loads((work / f"{arm}{repeat}" / "summary.json").read_text())
            for arm in ("full", "replay")
        )
        by_shape = [
            {(cell["target"], cell["c"], cell["budget"]): cell for cell in run["cells"]}
            for run in (full, replay)
        ]
        expected = {(t, 1, 1) for t in (2048, 16384, 65536)} | {(2048, 1, 1024), (2048, 8, 768)}
        if any(cells.keys() != expected for cells in by_shape):
            raise RuntimeError("missing or unexpected served speed cell")
        for shape in sorted(expected):
            a, b = (cells[shape] for cells in by_shape)
            target, c, budget = shape
            if budget == 1:
                comparisons.append(
                    {
                        "repeat": repeat,
                        "target": target,
                        "c": c,
                        "ttft_ratio": b["requests"][0]["ttft"] / a["requests"][0]["ttft"],
                        "prefill_rate_ratio": b["requests"][0]["prefill_tok_s"]
                        / a["requests"][0]["prefill_tok_s"],
                    }
                )
                continue
            ak, bk = (cell["by_matched_k"] for cell in (a, b))
            common = [k for k in ak.keys() & bk.keys() if min(ak[k]["count"], bk[k]["count"]) >= 32]
            if not common or any(
                r["output_tokens"] < 0.8 * budget for r in a["requests"] + b["requests"]
            ):
                inconclusive.append((repeat, c, "insufficient matched rounds or output"))
                continue
            outputs = [{r["seed"]: r["output_tokens"] for r in arm["requests"]} for arm in (a, b)]
            ao, bo = outputs
            if len(ao) != c or ao.keys() != bo.keys():
                raise RuntimeError("missing or unpaired decode requests")
            if any(abs(ao[seed] - bo[seed]) > 0.05 * max(ao[seed], bo[seed]) for seed in ao):
                inconclusive.append((repeat, c, "different paired output totals"))
                continue
            all_k = histogram_distance(
                a["k_histogram_by_concurrency"], b["k_histogram_by_concurrency"]
            )
            matched_k = histogram_distance(
                {k: v["count"] for k, v in ak.items()}, {k: v["count"] for k, v in bk.items()}
            )
            if max(all_k, matched_k) > 0.15:
                inconclusive.append((repeat, c, "different K mix"))
                continue
            k = max(common, key=lambda k: (min(ak[k]["count"], bk[k]["count"]), int(k)))
            av, bv = ak[k], bk[k]
            acceptance = (
                bv["tokens_per_round"] / av["tokens_per_round"] if av["tokens_per_round"] else 0
            )
            if not 0.9 <= acceptance <= 1.1:
                inconclusive.append((repeat, c, "different tokens per round"))
                continue
            comparisons.append(
                {
                    "repeat": repeat,
                    "c": c,
                    "k": int(k),
                    "output_tokens": [sum(ao.values()), sum(bo.values())],
                    "k_mix_distance": {"all_rounds": all_k, "matched_concurrency": matched_k},
                    "round_latency_ratio": bv["median_round_ms"] / av["median_round_ms"],
                    "tokens_per_round_ratio": acceptance,
                    "decode_rate_ratio": bv["decode_tok_s"] / av["decode_tok_s"],
                }
            )
    print(json.dumps({"comparisons": comparisons, "inconclusive": inconclusive}, indent=2))
    for c in (1, 8):
        if (
            sum(row["c"] == c and row.get("decode_rate_ratio", 1.0) < 0.95 for row in comparisons)
            == 2
        ):
            raise RuntimeError(f"repeatable C{c} served decode slowdown above 5%")
    if inconclusive:
        raise SystemExit(2)


parser = argparse.ArgumentParser()
parser.add_argument(
    "command", choices=("drive", "summary", "checkpoint-speed", "compare-full", "compare-served")
)
parser.add_argument("work", type=Path)
parser.add_argument("--reverse", action="store_true")
parser.add_argument("--mode", choices=("full", "replay"))
args = parser.parse_args()
if args.command == "drive":
    drive(args.work, args.reverse)
elif args.command == "summary":
    if args.mode is None:
        parser.error("summary needs --mode")
    summary(args.work, args.mode)
elif args.command == "checkpoint-speed":
    checkpoint_speed(args.work)
elif args.command == "compare-full":
    compare_full(args.work)
else:
    compare_served(args.work)
