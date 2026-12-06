"""Analysis of one or more ladder jobs: accuracy, paired differences, ladders, temperature.

A report joins jobs on their items. Jobs run with the same seed and levels against different
server processes (another sampler mode, another model) are therefore compared on identical
questions. Jobs with different seeds or levels share no items and are compared through their
ladder positions. A report is refused when one item id carries different text in two jobs.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .runner import PLACEMENT_FILE, RACING_FILE, SERVER_FILE, SPEC_FILE, WINDOWS_FILE
from .stats import (
    ItemScores,
    fit_ladder,
    fit_quadratic,
    identity_draw,
    macro_accuracy,
    percentile,
    quadratic_argmax,
    resample,
    wilson_interval,
)
from .store import TRIALS_FILE, item_scores, load_trials

REPORT_SCHEMA_VERSION = 1
_LADDER_REPLICATES = 300
# Standard errors by which a level's success must exceed the success of the level below it to
# be reported as an inversion: a one-sided 0.5% test, strict because a report checks every
# adjacent pair of levels of every family.
_INVERSION_Z = 2.576
# Key of the single temperature sweep that `joint_sweep` forms from the arms of every job.
JOINT_SWEEP = "all jobs"


class ReportError(ValueError):
    """Raised when the requested jobs cannot be loaded or joined."""


@dataclass(frozen=True)
class JobData:
    label: str
    job_dir: Path
    spec: dict[str, Any]
    server: dict[str, Any]
    rows: list[dict[str, Any]]
    windows: list[dict[str, Any]]
    placement: dict[str, Any]
    racing: list[dict[str, Any]]


def find_job_dir(run: Path, job_id: str | None) -> Path:
    """Resolve a coordinator run directory, or a job directory, to one ladder job directory."""
    if (run / TRIALS_FILE).exists():
        return run
    candidates = sorted(path.parent for path in run.glob(f"backends/*/{TRIALS_FILE}"))
    if job_id is not None:
        candidates = [path for path in candidates if path.name == job_id]
    if len(candidates) != 1:
        found = ", ".join(path.name for path in candidates) or "none"
        raise ReportError(f"{run}: expected one ladder job, found {found}; select one with --job")
    return candidates[0]


def _read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def load_job(label: str, job_dir: Path) -> JobData:
    if not (job_dir / SPEC_FILE).exists():
        raise ReportError(f"{job_dir} is not a ladder job directory")
    return JobData(
        label=label,
        job_dir=job_dir,
        spec=_read_json(job_dir / SPEC_FILE, {}),
        server=_read_json(job_dir / SERVER_FILE, {}),
        rows=list(load_trials(job_dir / TRIALS_FILE).values()),
        windows=_read_json(job_dir / WINDOWS_FILE, []),
        placement=_read_json(job_dir / PLACEMENT_FILE, {}),
        racing=_read_json(job_dir / RACING_FILE, []),
    )


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _present(rows: Sequence[dict[str, Any]], key: str) -> list[float]:
    return [row[key] for row in rows if row.get(key) is not None]


def _arm_usage(
    rows: list[dict[str, Any]], concurrency: int, budget: float | None
) -> dict[str, Any]:
    """Cost and speed of one arm from its completed main-stage trials."""
    tokens = _present(rows, "completion_tokens")
    accepted = sum(_present(rows, "accepted_prediction_tokens"))
    rejected = sum(_present(rows, "rejected_prediction_tokens"))
    correct = sum(1 for row in rows if row["correct"])
    # A request's own decode rate, taken where every lane was busy. Multiplied by the lane
    # count it estimates the aggregate rate the server would reach running this arm alone,
    # which a mixed batch cannot measure directly.
    rates = [
        row["decode_tok_s"]
        for row in rows
        if row.get("decode_tok_s") is not None and row["concurrency"] == concurrency
    ]
    rate = _mean(rates)
    total_tokens = sum(tokens)
    reasoning = _present(rows, "reasoning_tokens")
    return {
        "trials": len(rows),
        # Share of trials whose reasoning reached the arm's cap, when the arm sets one.
        "reasoning_cap_rate": sum(1 for value in reasoning if value >= budget) / len(reasoning)
        if isinstance(budget, (int, float)) and reasoning
        else None,
        "mean_completion_tokens": _mean(tokens),
        "mean_reasoning_tokens": _mean(_present(rows, "reasoning_tokens")),
        "format_failure_rate": sum(1 for row in rows if row["parsed"] is None) / len(rows)
        if rows
        else None,
        "truncated_rate": sum(1 for row in rows if row.get("finish_reason") == "length") / len(rows)
        if rows
        else None,
        "draft_acceptance": accepted / (accepted + rejected) if accepted + rejected else None,
        "request_decode_tokens_per_second": rate,
        "correct_per_million_tokens": 1e6 * correct / total_tokens if total_tokens else None,
        "solved_per_hour": 3600.0 * concurrency * rate * correct / total_tokens
        if rate is not None and total_tokens
        else None,
    }


def _family_costs(rows: list[dict[str, Any]], body: dict[str, Any]) -> list[dict[str, Any]]:
    """Where one arm's tokens went, by family: what each family costs for what it measures."""
    budget = body.get("thinking_token_budget")
    total = sum(_present(rows, "completion_tokens"))
    by_family: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row)
    costs = []
    for family, trials in sorted(by_family.items()):
        tokens = _present(trials, "completion_tokens")
        reasoning = _present(trials, "reasoning_tokens")
        costs.append(
            {
                "family": family,
                "levels": sorted({row["level"] for row in trials}),
                "trials": len(trials),
                "accuracy": sum(1 for row in trials if row["correct"]) / len(trials),
                "mean_completion_tokens": _mean(tokens),
                "token_share": sum(tokens) / total if total else None,
                # Trials whose reasoning ran into the arm's cap. A family that fails mostly
                # here is measuring the cap, not the task: raise the cap or lower its levels.
                "reasoning_cap_rate": sum(1 for value in reasoning if value >= budget)
                / len(reasoning)
                if isinstance(budget, (int, float)) and reasoning
                else None,
                "truncated_rate": sum(1 for row in trials if row.get("finish_reason") == "length")
                / len(trials),
            }
        )
    return costs


def _token_tables(
    scores: Sequence[ItemScores], rows: Sequence[dict[str, Any]], arms: Sequence[str]
) -> list[dict[str, list[float | None]]]:
    """Output tokens of each arm on each item, aligned with the score tables' item order."""
    spent: dict[tuple[str, str], float] = {
        (row["arm"], row["item"]): row["completion_tokens"]
        for row in rows
        if row["stage"] == "main" and row.get("completion_tokens") is not None
    }
    return [
        {arm: [spent.get((arm, item)) for item in table.items] for arm in arms} for table in scores
    ]


def _token_ratio(
    tables: Sequence[dict[str, list[float | None]]],
    arm: str,
    baseline: str,
    draw: Sequence[Sequence[int]],
) -> float:
    """Output tokens of `arm` over those of `baseline`, on the drawn items both ran."""
    spent = 0.0
    reference = 0.0
    for table, indices in zip(tables, draw, strict=True):
        own = table[arm]
        other = table[baseline]
        for index in indices:
            a = own[index]
            b = other[index]
            if a is not None and b is not None:
                spent += a
                reference += b
    return spent / reference if reference else math.nan


def _ladder_position(rows: list[dict[str, Any]], seed: int) -> dict[str, Any] | None:
    """The level one arm solves half the time on one family, with a bootstrap interval.

    The trials locate that level only between the lowest and highest level the arm ran. Beyond
    them the fitted curve is unconstrained, and an arm that fails (or solves) nearly everything
    has a slope near zero that puts the crossing arbitrarily far away. The estimate and both
    interval ends are therefore clamped to the levels run: a value equal to `lowest_level` or
    `highest_level` means "at or beyond that level".
    """
    if not rows:
        return None
    by_level: dict[int, list[int]] = {}
    for row in rows:
        by_level.setdefault(row["level"], []).append(int(row["correct"]))
    lowest = min(by_level)
    highest = max(by_level)

    def level_50(samples: dict[int, list[int]]) -> float | None:
        fit = fit_ladder([(level, sum(v), len(v)) for level, v in samples.items()])
        crossing = fit.level_50 if fit is not None else None
        return None if crossing is None else min(max(crossing, lowest), highest)

    rng = random.Random(seed)
    draws = []
    for _ in range(_LADDER_REPLICATES):
        value = level_50(
            {level: rng.choices(values, k=len(values)) for level, values in by_level.items()}
        )
        if value is not None:
            draws.append(value)
    draws.sort()
    return {
        "level_50": level_50(by_level),
        "low": percentile(draws, 0.025) if draws else None,
        "high": percentile(draws, 0.975) if draws else None,
        "lowest_level": lowest,
        "highest_level": highest,
        "levels": {
            str(level): {"correct": sum(values), "trials": len(values)}
            for level, values in sorted(by_level.items())
        },
    }


def _level_inversions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adjacent levels of one family in one job where the higher level is solved more often.

    A ladder presupposes that success falls with the level; where it rises, the levels do not
    measure difficulty and the family's ladder position is not a score. The arms of a job share
    their items, so the trials of one item are not independent: each item contributes its mean
    score over the arms that ran it, and two levels are compared through the standard errors of
    those item means.
    """
    scores: dict[int, dict[str, list[int]]] = {}
    for row in rows:
        scores.setdefault(row["level"], {}).setdefault(row["item"], []).append(int(row["correct"]))
    summary = {}
    for level, items in scores.items():
        if len(items) < 2:
            continue
        means = [sum(values) / len(values) for values in items.values()]
        mean = sum(means) / len(means)
        variance = sum((value - mean) ** 2 for value in means) / (len(means) - 1)
        summary[level] = (mean, variance / len(means), len(means))
    inversions = []
    levels = sorted(summary)
    for lower, higher in itertools.pairwise(levels):
        low_mean, low_variance, low_items = summary[lower]
        high_mean, high_variance, high_items = summary[higher]
        if high_mean - low_mean > _INVERSION_Z * math.sqrt(low_variance + high_variance):
            inversions.append(
                {
                    "lower_level": lower,
                    "higher_level": higher,
                    "lower_accuracy": low_mean,
                    "higher_accuracy": high_mean,
                    "lower_items": low_items,
                    "higher_items": high_items,
                }
            )
    return inversions


def _temperature_analysis(
    arms: list[dict[str, Any]],
    best: str,
    replicate_delta: dict[tuple[str, str], list[float]],
    versus_best: dict[str, dict[str, Any]],
    delta: float,
) -> dict[str, Any] | None:
    """Rank the arms of one temperature sweep against its best arm and recommend one.

    `arms` is the sweep in ascending temperature and `best` its most accurate arm.
    `replicate_delta[(arm, best)]` holds the bootstrap draws of each other arm's paired
    difference to the best arm, and `versus_best[arm]` their summary.

    Racing leaves an eliminated arm with the early items only, so the arms' own accuracies
    describe different items. Every comparison between arms here therefore uses the paired
    differences, which count the items both arms ran.
    """
    if len(arms) < 2:
        return None
    ids = [arm["arm"] for arm in arms]
    others = [arm for arm in ids if arm != best]
    by_id = {arm["arm"]: arm for arm in arms}
    replicates = len(replicate_delta[(others[0], best)])

    # A parabola locates an optimum only inside a bracket. With the best arm at an end of the
    # sweep, accuracy has not been seen to fall on that side, and a curve through the arms
    # would still report an interior peak; the open end is reported instead.
    best_temperature = by_id[best]["temperature"]
    if best_temperature <= arms[0]["temperature"]:
        open_end = "lowest"
    elif best_temperature >= arms[-1]["temperature"]:
        open_end = "highest"
    else:
        open_end = None
    # Greedy decoding (temperature zero) is ranked like any other arm, but it has no place on
    # a log-temperature axis and is left out of the fitted curve.
    sampled = [arm["arm"] for arm in arms if arm["temperature"] > 0]
    log_temperature = {arm: math.log(by_id[arm]["temperature"]) for arm in sampled}
    weight = {
        arm: by_id[arm]["items"] if arm == best else versus_best[arm]["common_items"]
        for arm in sampled
    }

    wins = dict.fromkeys(ids, 0.0)
    optima = []
    for index in range(replicates):
        # Each arm's paired difference to the best arm in this draw; the best arm is at zero.
        values = {best: 0.0}
        for arm in others:
            value = replicate_delta[(arm, best)][index]
            if not math.isnan(value):
                values[arm] = value
        top = max(values.values())
        leaders = [arm for arm, value in values.items() if value == top]
        for arm in leaders:
            wins[arm] += 1.0 / len(leaders)
        if open_end is None:
            fit = fit_quadratic(
                [
                    (log_temperature[arm], values[arm], weight[arm])
                    for arm in sampled
                    if arm in values
                ]
            )
            if fit is not None:
                optima.append(
                    math.exp(
                        quadratic_argmax(
                            fit, log_temperature[sampled[0]], log_temperature[sampled[-1]]
                        )
                    )
                )
    optima.sort()
    # An arm leaves the plateau only when it is resolved as worse, its paired interval against
    # the best arm lying wholly below zero, and its estimated deficit exceeds `delta`. Arms
    # the trials cannot separate from the best, and arms behind by less than `delta`, stay.
    plateau = [
        arm
        for arm in ids
        if arm == best or versus_best[arm]["high"] >= 0 or versus_best[arm]["difference"] >= -delta
    ]

    def efficiency(arm: str) -> float:
        usage = by_id[arm]
        value = usage["solved_per_hour"] or usage["correct_per_million_tokens"]
        return value if value is not None else -math.inf

    return {
        "arms": ids,
        "best_observed": best,
        "open_end": open_end,
        "probability_best": {arm: wins[arm] / replicates for arm in ids},
        "plateau": plateau,
        "recommended": max(plateau, key=efficiency),
        "fitted_optimum": {
            "temperature": percentile(optima, 0.5),
            "low": percentile(optima, 0.1),
            "high": percentile(optima, 0.9),
        }
        if optima
        else None,
        "versus_best": [versus_best[arm] for arm in others],
    }


def build_report(
    jobs: Sequence[JobData],
    baseline: str | None = None,
    delta: float = 0.02,
    replicates: int = 1000,
    seed: int = 0,
    joint_sweep: bool = False,
) -> dict[str, Any]:
    """Compute the full analysis of the given jobs.

    `baseline` names the arm every other arm is compared with; it defaults to the first job's
    reference arm. `delta` is the accuracy margin inside which an arm counts as tied with the
    best arm of its temperature sweep. Each job's temperature arms form one sweep; with
    `joint_sweep`, the temperature arms of all jobs form a single sweep, for one model's sweep
    run as several jobs on shared items, one temperature or a few per job. Raises ReportError
    when the jobs disagree about an item.
    """
    if not jobs:
        raise ReportError("no ladder jobs to report")
    qualify = len(jobs) > 1

    def arm_name(job: JobData, arm_id: str) -> str:
        return f"{job.label}:{arm_id}" if qualify else arm_id

    digests: dict[str, tuple[str, str]] = {}
    rows: list[dict[str, Any]] = []
    arms: list[dict[str, Any]] = []
    for job in jobs:
        for arm in job.spec["arms"]:
            temperature = arm["body"].get("temperature")
            arms.append(
                {
                    "arm": arm_name(job, arm["id"]),
                    "job": job.label,
                    "temperature": temperature if isinstance(temperature, (int, float)) else None,
                    "body": arm["body"],
                }
            )
        for row in job.rows:
            if row["status"] != "ok":
                continue
            known = digests.setdefault(row["item"], (row["digest"], job.label))
            if known[0] != row["digest"]:
                raise ReportError(
                    f"item {row['item']} differs between jobs {known[1]} and {job.label}: "
                    "they were generated by different versions of the task family"
                )
            rows.append({**row, "arm": arm_name(job, row["arm"]), "job": job.label})
    arm_ids = [arm["arm"] for arm in arms]
    if baseline is None:
        baseline = arm_name(jobs[0], jobs[0].spec["reference_arm"])
    if baseline not in arm_ids:
        raise ReportError(f"unknown baseline arm {baseline!r}; arms are {', '.join(arm_ids)}")

    scores: list[ItemScores] = item_scores(rows, arm_ids)
    if not scores:
        raise ReportError("the jobs hold no completed main-stage trials")
    families = [table.family for table in scores]
    whole = identity_draw(scores)
    concurrency = {job.label: job.spec["concurrency"] for job in jobs}

    main_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arm_ids}
    all_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arm_ids}
    for row in rows:
        all_rows[row["arm"]].append(row)
        if row["stage"] == "main":
            main_rows[row["arm"]].append(row)

    for arm in arms:
        name = arm["arm"]
        arm["accuracy"] = macro_accuracy(scores, name, whole)
        arm["items"] = sum(
            1 for table in scores for value in table.scores[name] if value is not None
        )
        arm["families"] = {}
        for family, table in zip(families, scores, strict=True):
            values = [value for value in table.scores[name] if value is not None]
            interval = wilson_interval(sum(values), len(values))
            arm["families"][family] = {
                "accuracy": sum(values) / len(values) if values else None,
                "correct": sum(values),
                "trials": len(values),
                "low": interval[0],
                "high": interval[1],
            }
        arm.update(
            _arm_usage(
                main_rows[name], concurrency[arm["job"]], arm["body"].get("thinking_token_budget")
            )
        )
    arms = [arm for arm in arms if arm["items"]]
    arm_ids = [arm["arm"] for arm in arms]
    if baseline not in arm_ids:
        raise ReportError(f"baseline arm {baseline!r} has no completed main-stage trials")

    # One set of stratified item draws serves every interval, so all of them are paired.
    sweeps: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        if arm["temperature"] is not None:
            sweeps.setdefault(JOINT_SWEEP if joint_sweep else arm["job"], []).append(arm)
    best_of = {
        sweep: max(group, key=lambda arm: arm["accuracy"])["arm"] for sweep, group in sweeps.items()
    }
    pairs = {(arm, baseline) for arm in arm_ids if arm != baseline}
    for sweep, group in sweeps.items():
        pairs.update((arm["arm"], best_of[sweep]) for arm in group if arm["arm"] != best_of[sweep])
    replicate_accuracy: dict[str, list[float]] = {arm: [] for arm in arm_ids}
    replicate_delta: dict[tuple[str, str], list[float]] = {pair: [] for pair in pairs}
    tokens = _token_tables(scores, rows, arm_ids)
    replicate_tokens: dict[tuple[str, str], list[float]] = {pair: [] for pair in pairs}
    rng = random.Random(seed)
    for _ in range(replicates):
        draw = resample(scores, rng)
        for arm in arm_ids:
            replicate_accuracy[arm].append(macro_accuracy(scores, arm, draw))
        for pair in pairs:
            first, second = pair
            replicate_delta[pair].append(
                macro_accuracy(scores, first, draw, second)
                - macro_accuracy(scores, second, draw, first)
            )
            replicate_tokens[pair].append(_token_ratio(tokens, first, second, draw))

    for arm in arms:
        draws = sorted(v for v in replicate_accuracy[arm["arm"]] if not math.isnan(v))
        arm["low"] = percentile(draws, 0.025)
        arm["high"] = percentile(draws, 0.975)

    def summarize(pair: tuple[str, str]) -> dict[str, Any]:
        first, second = pair
        draws = sorted(v for v in replicate_delta[pair] if not math.isnan(v))
        better = sum(1.0 if v > 0 else 0.5 if v == 0 else 0.0 for v in draws)
        ratios = sorted(v for v in replicate_tokens[pair] if not math.isnan(v))
        common = sum(
            1
            for table in scores
            for a, b in zip(table.scores[first], table.scores[second], strict=True)
            if a is not None and b is not None
        )
        return {
            "arm": first,
            "versus": second,
            "difference": macro_accuracy(scores, first, whole, second)
            - macro_accuracy(scores, second, whole, first),
            "low": percentile(draws, 0.025),
            "high": percentile(draws, 0.975),
            "probability_better": better / len(draws) if draws else None,
            "common_items": common,
            # Below one, the arm reached its answers on the shared items with fewer tokens.
            "token_ratio": _token_ratio(tokens, first, second, whole),
            "token_ratio_low": percentile(ratios, 0.025),
            "token_ratio_high": percentile(ratios, 0.975),
        }

    paired = {pair: summarize(pair) for pair in pairs}
    temperature = {}
    for sweep, group in sweeps.items():
        best = best_of[sweep]
        analysis = _temperature_analysis(
            sorted(group, key=lambda arm: arm["temperature"]),
            best,
            replicate_delta,
            {arm["arm"]: paired[(arm["arm"], best)] for arm in group if arm["arm"] != best},
            delta,
        )
        if analysis is not None:
            temperature[sweep] = analysis

    ladders: dict[str, dict[str, Any]] = {}
    external = {f["name"] for job in jobs for f in job.spec["families"] if f["external"]}
    for family in families:
        if family in external:
            continue
        ladders[family] = {}
        for index, arm in enumerate(arm_ids):
            position = _ladder_position(
                [row for row in all_rows[arm] if row["family"] == family], seed + index
            )
            if position is not None:
                ladders[family][arm] = position
    inversions = [
        {"job": job.label, "family": family, **inversion}
        for job in jobs
        for family in ladders
        for inversion in _level_inversions(
            [row for row in rows if row["job"] == job.label and row["family"] == family]
        )
    ]

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "delta": delta,
        "replicates": replicates,
        "baseline": baseline,
        "families": families,
        "jobs": [
            {
                "label": job.label,
                "job_dir": str(job.job_dir),
                "concurrency": job.spec["concurrency"],
                "seed": job.spec["seed"],
                "reference_arm": arm_name(job, job.spec["reference_arm"]),
                "server": job.server,
                "placement": job.placement,
                "racing": job.racing,
                "windows": job.windows,
                "failed_trials": sum(1 for row in job.rows if row["status"] != "ok"),
            }
            for job in jobs
        ],
        "arms": arms,
        "family_costs": _family_costs(
            main_rows[baseline], next(arm["body"] for arm in arms if arm["arm"] == baseline)
        ),
        "comparisons": [paired[(arm, baseline)] for arm in arm_ids if arm != baseline],
        "temperature": temperature,
        "ladders": ladders,
        "level_inversions": inversions,
    }


def _percent(value: float | None, digits: int = 1) -> str:
    return "-" if value is None or math.isnan(value) else f"{100 * value:.{digits}f}%"


def _points(value: float | None) -> str:
    return "-" if value is None or math.isnan(value) else f"{100 * value:+.1f}"


def _plain(value: float | None, digits: int = 1) -> str:
    return "-" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def _ladder_level(value: float | None, position: dict[str, Any]) -> str:
    """One ladder-position value; a value clamped to the levels run prints as that bound."""
    if value is None or math.isnan(value):
        return "-"
    if value <= position["lowest_level"]:
        return f"≤{position['lowest_level']}"
    if value >= position["highest_level"]:
        return f"≥{position['highest_level']}"
    return f"{value:.2f}"


def _table(
    header: Sequence[str], rows: Sequence[Sequence[str]], numeric_from: int = 1
) -> list[str]:
    align = ["---" if index < numeric_from else "---:" for index in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    families = report["families"]
    arms = report["arms"]
    out = ["# Ladder report", ""]

    out.append("## Jobs")
    out.append("")
    job_rows = []
    for job in report["jobs"]:
        engine = job["server"].get("engine") or {}
        job_rows.append(
            [
                job["label"],
                str(engine.get("model_id", "-")),
                str(engine.get("target", "-")),
                str(engine.get("p_less", "-")),
                str(engine.get("spec", "-")),
                str(engine.get("kv_dtype", "-")),
                str(job["concurrency"]),
                str(job["failed_trials"]),
            ]
        )
    out.extend(
        _table(
            ["Job", "Model", "Target", "P-less", "Speculation", "KV", "Concurrency", "Failed"],
            job_rows,
            numeric_from=6,
        )
    )

    out.append("## Accuracy and cost per arm")
    out.append("")
    out.append(
        "Accuracy is the mean over families of the per-family accuracy, with a 95% bootstrap "
        "interval over items. Tokens are per trial. Solved per hour estimates what the job's "
        "concurrency would solve running that arm alone."
    )
    out.append("")
    arm_rows = [
        [
            arm["arm"],
            _plain(arm["temperature"], 2),
            str(arm["items"]),
            f"{_percent(arm['accuracy'])} [{_percent(arm['low'])}, {_percent(arm['high'])}]",
            *[_percent(arm["families"][family]["accuracy"]) for family in families],
            _plain(arm["mean_completion_tokens"], 0),
            _plain(arm["mean_reasoning_tokens"], 0),
            _percent(arm["format_failure_rate"]),
            _percent(arm["reasoning_cap_rate"]),
            _percent(arm["truncated_rate"]),
            _percent(arm["draft_acceptance"]),
            _plain(arm["request_decode_tokens_per_second"]),
            _plain(arm["solved_per_hour"], 0),
        ]
        for arm in arms
    ]
    out.extend(
        _table(
            [
                "Arm",
                "T",
                "Items",
                "Accuracy",
                *families,
                "Output tokens",
                "Reasoning tokens",
                "No answer",
                "Reasoning capped",
                "Truncated",
                "Draft accepted",
                "Request tok/s",
                "Solved/hour",
            ],
            arm_rows,
        )
    )

    out.append(f"## Cost per family: `{report['baseline']}`")
    out.append("")
    out.append(
        "Reasoning capped is the share of trials whose reasoning reached the arm's "
        "`thinking_token_budget`; a family that mostly fails there measures the cap."
    )
    out.append("")
    out.extend(
        _table(
            [
                "Family",
                "Levels",
                "Trials",
                "Accuracy",
                "Output tokens",
                "Share of tokens",
                "Reasoning capped",
                "Truncated",
            ],
            [
                [
                    cost["family"],
                    ", ".join(str(level) for level in cost["levels"]),
                    str(cost["trials"]),
                    _percent(cost["accuracy"]),
                    _plain(cost["mean_completion_tokens"], 0),
                    _percent(cost["token_share"]),
                    _percent(cost["reasoning_cap_rate"]),
                    _percent(cost["truncated_rate"]),
                ]
                for cost in report["family_costs"]
            ],
            numeric_from=2,
        )
    )

    if report["comparisons"]:
        out.append(f"## Paired difference against `{report['baseline']}`")
        out.append("")
        out.append(
            "Each row uses only the items both arms ran. Intervals are 95%; P(better) is the "
            "share of bootstrap draws in which the arm beat the baseline. Token ratio is the "
            "arm's output tokens over the baseline's on those items: below 1 is cheaper."
        )
        out.append("")
        out.extend(
            _table(
                [
                    "Arm",
                    "Common items",
                    "Accuracy difference (pp)",
                    "95% interval (pp)",
                    "P(better)",
                    "Token ratio",
                    "95% interval",
                ],
                [
                    [
                        row["arm"],
                        str(row["common_items"]),
                        _points(row["difference"]),
                        f"[{_points(row['low'])}, {_points(row['high'])}]",
                        _plain(row["probability_better"], 3),
                        _plain(row["token_ratio"], 3),
                        "[{}, {}]".format(
                            _plain(row["token_ratio_low"], 3), _plain(row["token_ratio_high"], 3)
                        ),
                    ]
                    for row in report["comparisons"]
                ],
            )
        )

    for sweep, analysis in report["temperature"].items():
        out.append(f"## Temperature: {sweep}")
        out.append("")
        optimum = analysis["fitted_optimum"]
        if optimum is not None:
            out.append(
                f"- Fitted optimum (quadratic in log T): {optimum['temperature']:.2f}, "
                f"80% interval [{optimum['low']:.2f}, {optimum['high']:.2f}]. It is fitted to "
                "the paired differences against the best arm, interpolates between the arms, "
                "and shows where to add one; it is not a measured arm."
            )
        out.append(f"- Best observed arm: `{analysis['best_observed']}`.")
        if analysis["open_end"] is not None:
            out.append(
                f"- The best arm has the {analysis['open_end']} temperature of the sweep, so "
                "the sweep does not bracket an optimum and no curve is fitted: accuracy was "
                "not seen to fall beyond that arm."
            )
        out.append(
            "- Plateau (not resolved as worse than the best arm, or behind it by under "
            f"{100 * report['delta']:.0f} pp): "
            + ", ".join(f"`{arm}`" for arm in analysis["plateau"])
            + "."
        )
        out.append(
            f"- **Recommended: `{analysis['recommended']}`**, the most efficient arm of that set."
        )
        widths = [
            (row["high"] - row["low"]) / 2
            for row in analysis["versus_best"]
            if row["low"] is not None and not math.isnan(row["low"])
        ]
        if widths:
            out.append(
                f"- Resolution: paired 95% intervals against the best arm are up to "
                f"±{100 * max(widths):.1f} pp wide. An accuracy difference smaller than that "
                "is not resolved by these trials; more items narrow it."
            )
        out.append(
            "- P(best) is the share of bootstrap draws in which the arm's paired difference "
            "to the best observed arm is the largest; the best arm wins a draw when every "
            "difference is negative."
        )
        out.append("")
        versus = {row["arm"]: row for row in analysis["versus_best"]}
        out.extend(
            _table(
                ["Arm", "P(best)", "Difference to best (pp)", "95% interval (pp)"],
                [
                    [
                        arm,
                        _plain(analysis["probability_best"][arm], 3),
                        _points(versus[arm]["difference"]) if arm in versus else "best",
                        f"[{_points(versus[arm]['low'])}, {_points(versus[arm]['high'])}]"
                        if arm in versus
                        else "-",
                    ]
                    for arm in analysis["arms"]
                ],
            )
        )

    if report["ladders"]:
        out.append("## Ladder position")
        out.append("")
        out.append(
            "The level each arm solves half the time, with a 95% bootstrap interval. This is "
            "the ceiling-free score: a stronger model or a better sampler setting sits higher. "
            "`≤L` and `≥L` mark a value at or beyond the lowest or highest level that arm ran, "
            "where the trials bound it without locating it."
        )
        out.append("")
        ladder_families = list(report["ladders"])
        ladder_rows = []
        for arm in arms:
            cells = []
            for family in ladder_families:
                position = report["ladders"][family].get(arm["arm"])
                if position is None or position["level_50"] is None:
                    cells.append("-")
                    continue
                estimate, low, high = (
                    _ladder_level(position[key], position) for key in ("level_50", "low", "high")
                )
                # An interval that collapsed onto the same bound adds nothing to it.
                cells.append(estimate if low == high == estimate else f"{estimate} [{low}, {high}]")
            ladder_rows.append([arm["arm"], *cells])
        out.extend(_table(["Arm", *ladder_families], ladder_rows))

        out.append("## Accuracy by level")
        out.append("")
        out.append(
            "Share of trials solved at each level, with the trial count. A family is a ladder "
            "where this falls from left to right."
        )
        out.append("")
        for inversion in report["level_inversions"]:
            out.append(
                f"- **`{inversion['family']}` in job `{inversion['job']}` is not a ladder at "
                f"these levels**: level {inversion['higher_level']} is solved more often than "
                f"level {inversion['lower_level']} "
                f"({_percent(inversion['higher_accuracy'])} against "
                f"{_percent(inversion['lower_accuracy'])} of the items, over all arms). Its "
                "ladder position is not a score, and its level mapping or placement needs to "
                "change."
            )
        if report["level_inversions"]:
            out.append("")
        for family in ladder_families:
            positions = report["ladders"][family]
            levels = sorted(
                {int(level) for position in positions.values() for level in position["levels"]}
            )
            level_rows = []
            for arm in arms:
                counts = positions.get(arm["arm"], {}).get("levels", {})
                if not counts:
                    continue
                level_rows.append(
                    [
                        arm["arm"],
                        *(
                            f"{_percent(counts[str(level)]['correct'] / counts[str(level)]['trials'])}"
                            f" ({counts[str(level)]['trials']})"
                            if str(level) in counts
                            else "-"
                            for level in levels
                        ),
                    ]
                )
            out.append(f"### `{family}`")
            out.append("")
            out.extend(_table(["Arm", *(f"L{level}" for level in levels)], level_rows))

    for job in report["jobs"]:
        if job["placement"]:
            out.append(f"## Placement: {job['label']}")
            out.append("")
            out.extend(
                _table(
                    ["Family", "Levels", "Status", "Level at 50%"],
                    [
                        [
                            family,
                            ", ".join(str(level) for level in placed["levels"]),
                            placed["status"],
                            _plain(placed["level_50"], 2),
                        ]
                        for family, placed in job["placement"].items()
                    ],
                )
            )
            out.append("To run another job on the same items, pin these levels:")
            out.append("")
            out.append("```yaml")
            out.append("families:")
            out.extend(
                f"  {family}: {{levels: {placed['levels']}}}"
                for family, placed in job["placement"].items()
            )
            out.append("```")
            out.append("")
        if job["racing"]:
            out.append(f"## Racing: {job['label']}")
            out.append("")
            out.extend(
                _table(
                    ["Round", "Dropped arm", "Leader", "Difference (pp)", "P(better)"],
                    [
                        [
                            str(event["round"] + 1),
                            event["arm"],
                            event["leader"],
                            _points(event["difference"]),
                            _plain(event["probability_better"], 3),
                        ]
                        for event in job["racing"]
                    ],
                )
            )
        if job["windows"]:
            out.append(f"## Performance by concurrency: {job['label']}")
            out.append("")
            out.append(
                "Closed-loop client concurrency against one server process, measured while the "
                "benchmark's own trials ran. Decode tokens per second is the server's committed "
                "decode tokens over the window and includes the prefill that shared it."
            )
            out.append("")
            window_rows = []
            for window in job["windows"]:
                server = window["server"] or {}
                client = window["client"]
                window_rows.append(
                    [
                        str(window["concurrency"]),
                        _plain(window["seconds"], 0),
                        _plain(server.get("decode_tokens_per_second")),
                        _plain(server.get("mean_batch_rows"), 2),
                        _plain(server.get("tokens_per_request_round"), 2),
                        _percent(server.get("draft_acceptance")),
                        _plain(client["output_tokens_per_second"]),
                        _plain(client["request_decode_tokens_per_second_p50"]),
                        f"{_plain(client['ttft_ms_p50'], 0)} / {_plain(client['ttft_ms_p90'], 0)}",
                        str(client["requests"]),
                    ]
                )
            out.extend(
                _table(
                    [
                        "C",
                        "Seconds",
                        "Decode tok/s",
                        "Batch rows",
                        "Tokens/request-round",
                        "Draft accepted",
                        "Client output tok/s",
                        "Request tok/s p50",
                        "TTFT ms p50 / p90",
                        "Requests",
                    ],
                    window_rows,
                    numeric_from=0,
                )
            )
    return "\n".join(out)


def _json_safe(value: Any) -> Any:
    """Replace NaN, which JSON cannot represent, with null throughout a nested value."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def write_report(report: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "report.md").write_text(render_markdown(report), encoding="utf-8")
