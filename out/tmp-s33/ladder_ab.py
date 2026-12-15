"""Capture and compare the S35 T=1.0 ladder for S33 full and replay."""

import argparse
import json
import os
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

# Match S35's isolated Python entry point.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))

from ninfer_eval.config import load_config
from ninfer_eval.coordinator import Coordinator, plan_suite
from ninfer_eval.ladder.client import ChatClient
from ninfer_eval.ladder.report import build_report, load_job, write_report
from ninfer_eval.secrets import resolve_target

HERE = Path(__file__).resolve().parent
SUITE = "t10"
ITEMS = 220
MODES = ("full", "replay")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def idle_snapshot(client, model):
    deadline = time.monotonic() + 20
    while True:
        data = client.metrics()
        expected = {
            "model_id": model,
            "spec": "dspark",
            "adaptive_draft": "true",
            "generation_recovery": "true",
            "p_less": "true",
            "greedy": "false",
        }
        if data is None or any(data["engine"].get(k) != v for k, v in expected.items()):
            raise RuntimeError("ladder requires the launched p-less adaptive DSpark server")
        scheduler = data["scheduler"]
        if scheduler["max_concurrency"] != 16:
            raise RuntimeError("ladder requires 16 server lanes")
        if not (data["http"]["in_flight"] or scheduler["running"] or scheduler["waiting"]):
            return data
        if time.monotonic() >= deadline:
            raise RuntimeError("ladder server did not go idle")
        time.sleep(0.25)


def run_arm(directory, stop_by):
    model = os.environ["S33_MODEL_ID"]  # Set only after the supervised child is ready.
    if "deepseek expert owner map=same_layer-be5b9edda07bdaee " not in (
        directory / "server.log"
    ).read_text(encoding="utf-8"):
        raise RuntimeError("ladder server is not using the qualified static owner map")
    config = load_config(HERE / "ladder.yaml")
    target = replace(config.targets["pair"], model=model)
    before = idle_snapshot(ChatClient(resolve_target(target)), model)
    dump(directory / "before.json", before)
    suite = config.suite(SUITE)
    (job,) = suite.jobs
    # Start no more work near the hard stage cutoff. The outer supervisor bounds in-flight work,
    # server shutdown and process-group cleanup even if a request stalls.
    budget = min(job.backend_args["max_wall_seconds"], int(stop_by - time.monotonic() - 45))
    if budget <= 0:
        raise TimeoutError("ladder stage has no dispatch time left")
    job = replace(job, backend_args={**job.backend_args, "max_wall_seconds": budget})
    config = replace(
        config,
        targets={"pair": target},
        suites={SUITE: replace(suite, jobs=(job,))},
        runtime=replace(config.runtime, runs_dir=str(directory / "runs")),
    )
    started = time.monotonic()
    run = Coordinator(config, SUITE).run()
    after = idle_snapshot(ChatClient(resolve_target(target)), model)
    dump(directory / "after.json", after)
    dump(directory / "capture.json", {"run": run.name, "seconds": time.monotonic() - started})
    validated_job(directory)


def validated_job(directory):
    capture = read(directory / "capture.json")
    before, after = (read(directory / f"{edge}.json") for edge in ("before", "after"))
    job = load_job(
        directory.name.removeprefix("ladder-"),
        directory / "runs" / capture["run"] / "backends" / SUITE,
    )
    n = after["generation"]["requests_total"] - before["generation"]["requests_total"]
    if before["start_time_unix_s"] != after["start_time_unix_s"] or n != len(job.rows):
        raise RuntimeError(f"{job.label}: cannot attribute ladder trials to one server")
    if n != ITEMS or len({row["item"] for row in job.rows}) != ITEMS:
        raise RuntimeError(f"{job.label}: expected {ITEMS} distinct items; got {n} trials")
    if not any(w["concurrency"] == 16 and w["server"] for w in job.windows):
        raise RuntimeError(f"{job.label}: no measured C16 window")
    rows = []
    for row in job.rows:
        if row["stage"] != "main" or row["arm"] != SUITE:
            raise RuntimeError(f"{job.label}: unexpected stage or arm for {row['item']}")
        if row["status"] != "ok":
            error = row.get("error") or ""
            if not (error.startswith("HTTP 500:") and "generation_recovery_exhausted" in error):
                raise RuntimeError(
                    f"{job.label}: non-model request failure for {row['item']}: {error}"
                )
            rows.append({**row, "status": "ok", "parsed": None, "correct": False})
        else:
            rows.append(row)
    return replace(job, rows=rows)


def report(root):
    full, replay = (validated_job(root / f"ladder-{mode}") for mode in MODES)
    if full.spec != replay.spec or {row["item"] for row in full.rows} != {
        row["item"] for row in replay.rows
    }:
        raise RuntimeError("full and replay must have identical ladder settings and items")
    result = build_report([full, replay], baseline=f"full:{SUITE}")
    (delta,) = result["comparisons"]
    lines = [
        f"{ITEMS} matched LAD1 items across five families; p-less T=1.0 at C16.",
        "",
        "| Mode | Macro accuracy [95% CI] | Time (min) |",
        "|---|---:|---:|",
    ]
    for arm in result["arms"]:
        seconds = read(root / f"ladder-{arm['job']}" / "capture.json")["seconds"]
        lines.append(
            f"| {arm['job']} | {arm['accuracy']:.1%} [{arm['low']:.1%}, {arm['high']:.1%}] "
            f"| {seconds / 60:.1f} |"
        )
    long_prompts = Counter(
        row["family"] for row in full.rows if (row.get("prompt_tokens") or 0) > 128
    )
    lines += [
        "",
        (
            f"Replay minus full: {100 * delta['difference']:+.1f} pp "
            f"(paired 95% CI [{100 * delta['low']:+.1f}, {100 * delta['high']:+.1f}] pp)."
        ),
        "A CI of roughly ±8 pp only rules out large losses; it does not establish equivalence.",
        (
            f"Full-arm prompts above 128 tokens by family: {dict(sorted(long_prompts.items()))}. "
            "Short prompts do not exercise bounded replay."
        ),
    ]
    output = root / "ladder-comparison"
    write_report(result, output)
    text = "\n".join(lines) + "\n"
    (output / "S33.md").write_text(text, encoding="utf-8")
    print(text, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    arm = commands.add_parser("arm")
    arm.add_argument("directory", type=Path)
    arm.add_argument("stop_by", type=float)
    analyze = commands.add_parser("report")
    analyze.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        (plan,) = plan_suite(load_config(HERE / "ladder.yaml"), SUITE, for_run=True)
        if plan["total"] != ITEMS or plan["requested_concurrency"] != 16:
            raise RuntimeError(f"unexpected S33 ladder workload: {plan}")
        print(json.dumps(plan, indent=2))
    elif args.command == "arm":
        run_arm(args.directory, args.stop_by)
    else:
        report(args.root)


if __name__ == "__main__":
    main()
