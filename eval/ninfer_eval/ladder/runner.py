"""Trial execution for one ladder job: placement probes, the main stage, performance windows.

The job is a closed loop: each worker thread holds at most one request, so the number of
admitted workers is the client concurrency. During the main stage that number steps upward
through the configured concurrency levels, and the server's counters are read at each step's
window boundaries. The trials that keep the server busy during a window are ordinary benchmark
trials, so the performance measurement costs no generation of its own.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from .client import ChatClient, ChatResult, RequestCancelled, RequestError
from .placement import Band, choose_band
from .spec import Arm, LadderSpec
from .stats import identity_draw, macro_accuracy, paired_difference, percentile
from .store import TRIALS_FILE, TrialStore, item_scores, trial_key
from .tasks import LADDER_FAMILIES, ExternalFamily, Family, Item, grade, make_item, request_seed

# Main-stage items of a procedural family start at this index, so they never coincide with the
# placement probe's items (indices below `items_per_level`) at a level both stages use.
MAIN_INDEX_BASE = 1000

PLACEMENT_FILE = "placement.json"
RACING_FILE = "racing.json"
WINDOWS_FILE = "windows.json"
SERVER_FILE = "server.json"
SPEC_FILE = "spec.json"

_RACING_REPLICATES = 500
# The job stops when requests keep failing: at least this many failures and more than one
# failure per `_ERROR_RATIO` finished trials.
_MIN_ERRORS_TO_ABORT = 5
_ERROR_RATIO = 5

ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True)
class Trial:
    stage: str
    round: int
    item: Item
    arm: Arm

    @property
    def key(self) -> str:
        return trial_key(self.stage, self.item.item_id, self.arm.id)


class _Source(Protocol):
    """Thread-safe supply of trials. `finished` is called once per trial `next` returned."""

    def next(self) -> Trial | None: ...
    def finished(self, trial: Trial) -> None: ...


class _ListSource:
    def __init__(self, trials: list[Trial], store: TrialStore):
        self._trials = iter(trials)
        self._store = store
        self._lock = threading.Lock()

    def next(self) -> Trial | None:
        with self._lock:
            for trial in self._trials:
                if not self._store.completed(trial.key):
                    return trial
            return None

    def finished(self, trial: Trial) -> None:
        del trial


class _RacingSource:
    """Main-stage trials in rounds, dropping arms that fall clearly behind the leader.

    Dispatch never waits for a round to finish. When the last trial of a round completes, the
    worker that completed it compares every unprotected arm with the current leader on the
    items both ran, and an arm whose bootstrap probability of beating the leader is below the
    configured threshold receives no further trials. Decisions are appended to `racing.json`
    and restored from it on resume.
    """

    def __init__(self, rounds: list[list[Trial]], store: TrialStore, spec: LadderSpec, path: Path):
        self._rounds = rounds
        self._store = store
        self._spec = spec
        self._path = path
        self._lock = threading.Lock()
        self._round = 0
        self._position = 0
        self._outstanding = [0] * len(rounds)
        self._closed = [False] * len(rounds)
        self._evaluated = 0
        self._evaluating = False
        self.events: list[dict[str, Any]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        )
        self._eliminated = {event["arm"] for event in self.events}

    def next(self) -> Trial | None:
        with self._lock:
            while self._round < len(self._rounds):
                trials = self._rounds[self._round]
                while self._position < len(trials):
                    trial = trials[self._position]
                    self._position += 1
                    if trial.arm.id in self._eliminated or self._store.completed(trial.key):
                        continue
                    self._outstanding[self._round] += 1
                    return trial
                self._closed[self._round] = True
                self._round += 1
                self._position = 0
            return None

    def finished(self, trial: Trial) -> None:
        with self._lock:
            self._outstanding[trial.round] -= 1
        while self._claim_evaluation():
            decisions = self._decide()
            with self._lock:
                self.events.extend(decisions)
                self._eliminated.update(event["arm"] for event in decisions)
                if decisions:
                    self._path.write_text(json.dumps(self.events, indent=2) + "\n", "utf-8")
                self._evaluated += 1
                self._evaluating = False

    def _claim_evaluation(self) -> bool:
        """Reserve the next round for evaluation when it is complete and nobody else has it."""
        with self._lock:
            index = self._evaluated
            if (
                self._evaluating
                or index >= len(self._rounds)
                or not self._closed[index]
                or self._outstanding[index] != 0
            ):
                return False
            self._evaluating = True
            return True

    def _decide(self) -> list[dict[str, Any]]:
        racing = self._spec.racing
        with self._lock:
            index = self._evaluated
            eliminated = set(self._eliminated)
        # Nothing remains to save after the last round, and early rounds are too small to judge.
        if not racing.enabled or index + 1 < racing.min_rounds or index + 1 >= len(self._rounds):
            return []
        active = [arm.id for arm in self._spec.arms if arm.id not in eliminated]
        scores = item_scores(self._store.rows(), active)
        if not scores:
            return []
        whole = identity_draw(scores)
        standing = {arm: macro_accuracy(scores, arm, whole) for arm in active}
        ranked = [arm for arm in active if not math.isnan(standing[arm])]
        if not ranked:
            return []
        leader = max(ranked, key=lambda arm: standing[arm])
        protected = {self._spec.reference_arm, leader, *racing.protect}
        decisions = []
        for arm in ranked:
            if arm in protected:
                continue
            versus = paired_difference(
                scores, arm, leader, _RACING_REPLICATES, self._spec.seed + index
            )
            if versus.probability_better < racing.drop_probability:
                decisions.append(
                    {
                        "round": index,
                        "arm": arm,
                        "leader": leader,
                        "difference": versus.difference,
                        "probability_better": versus.probability_better,
                    }
                )
        return decisions


class _Gate:
    """Admits worker `i` once the concurrency limit exceeds `i`. The limit only rises.

    `drained` is set when the trial supply ends or the run stops; it releases workers that were
    never admitted and ends any open performance window.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._limit = 0
        self.drained = threading.Event()

    @property
    def limit(self) -> int:
        with self._condition:
            return self._limit

    def raise_limit(self, limit: int) -> None:
        with self._condition:
            self._limit = max(self._limit, limit)
            self._condition.notify_all()

    def admit(self, index: int) -> bool:
        with self._condition:
            while self._limit <= index and not self.drained.is_set():
                self._condition.wait(timeout=0.2)
            return not self.drained.is_set()

    def drain(self) -> None:
        self.drained.set()
        with self._condition:
            self._condition.notify_all()


def _counter(snapshot: dict[str, Any], section: str, name: str) -> float | None:
    group = snapshot.get(section)
    value = group.get(name) if isinstance(group, dict) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _delta(before: dict[str, Any], after: dict[str, Any], section: str, name: str) -> float | None:
    start = _counter(before, section, name)
    end = _counter(after, section, name)
    return None if start is None or end is None else end - start


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _server_window(before: dict[str, Any], after: dict[str, Any], seconds: float) -> dict[str, Any]:
    """Rates over a window from differences of NInfer's cumulative `/metrics.json` counters."""
    decode_tokens = _delta(before, after, "scheduler", "committed_decode_tokens")
    row_rounds = _delta(before, after, "scheduler", "decode_row_rounds")
    return {
        "decode_tokens": decode_tokens,
        "decode_tokens_per_second": _ratio(decode_tokens, seconds),
        "prefill_tokens": _delta(before, after, "scheduler", "computed_prefill_tokens"),
        # Requests decoding per round: equals the client concurrency when every lane is busy.
        "mean_batch_rows": _ratio(row_rounds, _delta(before, after, "scheduler", "decode_rounds")),
        "tokens_per_request_round": _ratio(decode_tokens, row_rounds),
        "draft_acceptance": _ratio(
            _delta(before, after, "speculative", "accepted_tokens"),
            _delta(before, after, "speculative", "draft_tokens"),
        ),
    }


def _quantile(values: list[float], q: float) -> float | None:
    return percentile(sorted(values), q) if values else None


class LadderRunner:
    """Runs one ladder job against one endpoint and leaves its artifacts in `job_dir`.

    `run` raises InterruptedError when `cancel` is set, and RuntimeError when the server
    rejects the request body, keeps failing, or admits fewer requests than the job drives.
    """

    def __init__(
        self,
        spec: LadderSpec,
        client: ChatClient,
        job_dir: Path,
        concurrency: int,
        cancel: threading.Event,
        retention: str,
        progress: ProgressCallback,
    ):
        self._spec = spec
        self._client = client
        self._job_dir = job_dir
        self._concurrency = concurrency
        self._cancel = cancel
        self._retention = retention
        self._progress = progress
        self._store = TrialStore(job_dir / TRIALS_FILE)
        self._families: dict[str, Family] = {}
        for family in spec.families:
            self._families[family.name] = (
                ExternalFamily(family.name, family.path)
                if family.path is not None
                else LADDER_FAMILIES[family.name]
            )
        self._deadline = time.monotonic() + spec.max_wall_seconds if spec.max_wall_seconds else None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._failure: str | None = None
        self._errors = 0
        self._finished: list[tuple[float, dict[str, Any]]] = []
        self._windows: list[dict[str, Any]] = []
        self._halt_snapshot: tuple[float, dict[str, Any] | None] | None = None
        self.budget_exhausted = False
        self._placement_unfinished = False

    def run(self) -> None:
        try:
            self._write_spec()
            self._check_server()
            bands = self._place()
            if bands is None:
                self._placement_unfinished = True
            else:
                self._run_main(bands)
        finally:
            self._store.close()

    @property
    def partial(self) -> bool:
        """The job stopped before its trial plan was complete and a resumed session continues
        it: its time budget ended, or placement awaits a failed trial's retry."""
        return self.budget_exhausted or self._placement_unfinished

    def _write_json(self, name: str, payload: Any) -> None:
        (self._job_dir / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _write_spec(self) -> None:
        spec = self._spec
        self._write_json(
            SPEC_FILE,
            {
                "seed": spec.seed,
                "reference_arm": spec.reference_arm,
                "concurrency": self._concurrency,
                "arms": [{"id": arm.id, "body": arm.body} for arm in spec.arms],
                "families": [
                    {
                        "name": family.name,
                        "external": family.external,
                        "levels": list(family.levels) if family.levels else None,
                        "items": family.items,
                    }
                    for family in spec.families
                ],
            },
        )

    def _check_server(self) -> None:
        snapshot = self._client.metrics()
        if snapshot is None:
            self._write_json(SERVER_FILE, {"metrics": False})
            return
        lanes = _counter(snapshot, "scheduler", "max_concurrency")
        self._write_json(
            SERVER_FILE,
            {
                "metrics": True,
                "engine": snapshot.get("engine"),
                "build": snapshot.get("build"),
                "max_concurrency": lanes,
            },
        )
        if lanes is not None and lanes < self._concurrency:
            raise RuntimeError(
                f"the job drives {self._concurrency} concurrent requests but the server admits "
                f"{int(lanes)}; restart it with --max-concurrency {self._concurrency} or lower "
                "the job's max_concurrency"
            )

    def _place(self) -> dict[str, tuple[int, ...]] | None:
        """Main-stage levels of every procedural family, or None while placement is unfinished:
        the time budget ended it, or a placement trial failed and awaits a resumed session.

        Placement is a function of the outcomes of the trials it plans alone, so a job resumed in
        another session reaches the levels an uninterrupted job would: each probe round decides
        from the trials of that round and the rounds before it, never from trials a later round,
        the refinement or an abandoned plan added, and the levels are recorded only once every
        planned placement trial has completed.
        """
        spec = self._spec
        bands = {
            family.name: family.levels
            for family in spec.families
            if not family.external and family.levels is not None
        }
        pending = [f.name for f in spec.families if not f.external and f.levels is None]
        if not pending:
            return bands
        placement = spec.placement
        probe = list(placement.probe_levels)
        stride = probe[-1] - probe[-2] if len(probe) > 1 else 2
        levels = {name: list(probe) for name in pending}
        reference = spec.arm(spec.reference_arm)
        counts: dict[str, dict[int, tuple[int, int]]] = {}
        planned: set[str] = set()
        for round_index in range(placement.max_rounds):
            trials = [
                Trial(
                    "placement",
                    round_index,
                    make_item(LADDER_FAMILIES[name], spec.seed, level, index),
                    reference,
                )
                for name in pending
                for level in levels[name]
                for index in range(placement.items_per_level)
            ]
            self._execute(_ListSource(trials, self._store), "placement", measure=False)
            planned.update(trial.key for trial in trials)
            counts = self._placement_counts(planned)
            # A family the reference arm still solves at least half the time at its highest
            # probed level has not reached its ladder yet: probe further up.
            unresolved = []
            for name in pending:
                top = max(levels[name])
                successes, attempts = counts.get(name, {}).get(top, (0, 0))
                if attempts and 2 * successes >= attempts:
                    levels[name] = [top + stride * (step + 1) for step in range(len(probe))]
                    unresolved.append(name)
            pending = unresolved
            if not pending or self.budget_exhausted:
                break
        placing = [f.name for f in spec.families if not f.external and f.levels is None]
        # The coarse probe locates the 50% level to within about one stride from a handful of
        # items. A second pass doubles the items on the four levels around that estimate, so
        # the band rests on the levels that matter rather than on the probe's sampling noise.
        refine = []
        for name in placing:
            fit = choose_band(counts.get(name, {}), placement).fit
            if fit is None or fit.level_50 is None:
                continue
            centre = math.floor(fit.level_50)
            for level in sorted({max(1, centre + offset) for offset in (-1, 0, 1, 2)}):
                refine.extend(
                    Trial(
                        "placement",
                        placement.max_rounds,
                        make_item(LADDER_FAMILIES[name], spec.seed, level, index),
                        reference,
                    )
                    for index in range(2 * placement.items_per_level)
                )
        if refine:
            self._execute(_ListSource(refine, self._store), "placement", measure=False)
            planned.update(trial.key for trial in refine)
            counts = self._placement_counts(planned)
        if self.budget_exhausted or not all(self._store.completed(key) for key in planned):
            return None
        report = {}
        for name in placing:
            band: Band = choose_band(counts.get(name, {}), placement)
            bands[name] = band.levels
            report[name] = {
                "levels": list(band.levels),
                "status": band.status,
                "level_50": band.fit.level_50 if band.fit else None,
                "probe": {
                    str(level): {"correct": k, "trials": n}
                    for level, (k, n) in sorted(counts.get(name, {}).items())
                },
            }
        self._write_json(PLACEMENT_FILE, report)
        return bands

    def _placement_counts(self, keys: set[str]) -> dict[str, dict[int, tuple[int, int]]]:
        """Outcomes `family -> level -> (successes, trials)` of the completed placement trials
        among `keys`. A refinement trial that repeats a probe item is that probe trial."""
        counts: dict[str, dict[int, tuple[int, int]]] = {}
        for row in self._store.rows():
            if row["status"] != "ok" or row["key"] not in keys:
                continue
            family = counts.setdefault(row["family"], {})
            successes, attempts = family.get(row["level"], (0, 0))
            family[row["level"]] = (successes + int(row["correct"]), attempts + 1)
        return counts

    def _main_rounds(self, bands: dict[str, tuple[int, ...]]) -> list[list[Trial]]:
        spec = self._spec
        per_family: list[list[Item]] = []
        for family in spec.families:
            source = self._families[family.name]
            if isinstance(source, ExternalFamily):
                items = source.items()
                per_family.append(items[: family.items] if family.items else items)
                continue
            levels = bands[family.name]
            per_family.append(
                [
                    make_item(
                        LADDER_FAMILIES[family.name],
                        spec.seed,
                        levels[index % len(levels)],
                        MAIN_INDEX_BASE + index // len(levels),
                    )
                    for index in range(family.items or 0)
                ]
            )
        longest = max(len(items) for items in per_family)
        # Rounds are cut the same way with racing on or off, so the item order depends only on
        # the seed, the families and levels, and the round size. Two jobs that share those
        # issue the same items in the same order, and partial jobs overlap from the start.
        size = spec.racing.round_items
        rounds = []
        for round_index in range(math.ceil(longest / size)):
            start = round_index * size
            items = [item for family in per_family for item in family[start : start + size]]
            # Every arm sees every item, and both orders are shuffled, so neither an arm nor a
            # family is confounded with position in the run or with a concurrency step.
            rng = random.Random(f"{spec.seed}/round/{round_index}")
            rng.shuffle(items)
            trials = []
            for item in items:
                arms = list(spec.arms)
                rng.shuffle(arms)
                trials.extend(Trial("main", round_index, item, arm) for arm in arms)
            rounds.append(trials)
        return rounds

    def _run_main(self, bands: dict[str, tuple[int, ...]]) -> None:
        rounds = self._main_rounds(bands)
        source = _RacingSource(rounds, self._store, self._spec, self._job_dir / RACING_FILE)
        try:
            self._execute(source, "main", measure=True, planned=sum(len(r) for r in rounds))
        finally:
            # A resumed job adds its windows to those of the sessions before it.
            path = self._job_dir / WINDOWS_FILE
            earlier = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            self._write_json(WINDOWS_FILE, earlier + self._windows)

    def _execute(
        self, source: _Source, phase: str, measure: bool, planned: int | None = None
    ) -> None:
        if self.budget_exhausted:
            return
        gate = _Gate()
        completed = sum(
            1 for row in self._store.rows() if row["stage"] == phase and row["status"] == "ok"
        )
        counter = [completed]
        threads = [
            threading.Thread(
                target=self._work, args=(index, source, gate, phase, counter, planned), daemon=True
            )
            for index in range(self._concurrency)
        ]
        if measure:
            threads.append(threading.Thread(target=self._measure, args=(gate,), daemon=True))
        else:
            gate.raise_limit(self._concurrency)
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            if self._cancel.is_set() and not self._stop.is_set():
                self._halt()
            if self._stop.is_set():
                gate.drain()
            for thread in threads:
                thread.join(timeout=0.05)
        if self._cancel.is_set():
            raise InterruptedError("run cancelled")
        if self._failure is not None:
            raise RuntimeError(self._failure)

    def _halt(self) -> None:
        with self._lock:
            first = not self._stop.is_set()
            self._stop.set()
        self._client.cancel()
        if first:
            # Read the counters as the lanes stop, so the open performance window of a
            # cancelled job can still be closed.
            self._halt_snapshot = self._snapshot()

    def _fail(self, message: str) -> None:
        with self._lock:
            if self._failure is None:
                self._failure = message
        self._halt()

    def _next(self, source: _Source) -> Trial | None:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            self.budget_exhausted = True
            return None
        return source.next()

    def _work(
        self,
        index: int,
        source: _Source,
        gate: _Gate,
        phase: str,
        counter: list[int],
        planned: int | None,
    ) -> None:
        if not gate.admit(index):
            return
        try:
            while not self._stop.is_set():
                trial = self._next(source)
                if trial is None:
                    gate.drain()
                    return
                row = self._store.append(self._run_trial(trial, gate.limit))
                with self._lock:
                    self._finished.append((time.monotonic(), row))
                    counter[0] += row["status"] == "ok"
                    completed = counter[0]
                    if row["status"] != "ok":
                        self._errors += 1
                    failing = (
                        self._errors >= _MIN_ERRORS_TO_ABORT
                        and self._errors * _ERROR_RATIO > len(self._finished)
                    )
                source.finished(trial)
                self._progress(phase, completed, planned if planned is not None else completed)
                if failing:
                    self._fail(f"requests keep failing; last error: {row['error']}")
        except RequestCancelled:
            return
        except RequestError as exc:
            self._fail(f"the server rejected a request: {exc}")
        except Exception as exc:  # A worker must never die silently and stall the job.
            self._fail(f"ladder worker failed: {exc!r}")

    def _run_trial(self, trial: Trial, concurrency: int) -> dict[str, Any]:
        item = trial.item
        row: dict[str, Any] = {
            "key": trial.key,
            "stage": trial.stage,
            "round": trial.round,
            "item": item.item_id,
            "family": item.family,
            "level": item.level,
            "digest": item.digest,
            "arm": trial.arm.id,
            "seed": request_seed(self._spec.seed, item.item_id, trial.arm.id),
            "concurrency": concurrency,
        }
        try:
            result = self._client.complete(
                [{"role": "user", "content": item.prompt}], {**trial.arm.body, "seed": row["seed"]}
            )
        except RequestError as exc:
            if exc.fatal:
                raise
            return {**row, "status": "error", "error": str(exc)}
        outcome = grade(self._families[item.family], item, result.content)
        row.update(
            status="ok",
            correct=outcome.correct,
            parsed=outcome.parsed,
            finished_at=datetime.now(UTC).isoformat(),
            **_usage_fields(result),
        )
        keep = self._retention == "all" or (self._retention == "errors" and not outcome.correct)
        if keep:
            row["content"] = result.content
            row["reasoning"] = result.reasoning
        return row

    def _snapshot(self) -> tuple[float, dict[str, Any] | None]:
        return time.monotonic(), self._client.metrics()

    def _measure(self, gate: _Gate) -> None:
        """Step the concurrency upward, recording one window per step.

        Each lower step is measured for a fixed window. The final step, the job's full
        concurrency, stays open until the trial supply ends or the job is cancelled, so it
        covers the rest of the run. A step that ends before or within its window is not
        recorded.
        """
        performance = self._spec.performance
        steps = sorted({c for c in performance.concurrency if c < self._concurrency})
        steps.append(self._concurrency)
        for step in steps:
            gate.raise_limit(step)
            if gate.drained.wait(performance.settle_seconds):
                return
            opened = self._snapshot()
            if step == self._concurrency:
                gate.drained.wait()
            elif gate.drained.wait(performance.window_seconds):
                return
            # A cancelled job closes its window on the counters read as it stopped.
            closed = self._halt_snapshot or self._snapshot()
            # The final window ends with the supply; one much shorter than the configured
            # window holds too few requests to be a rate and is left unmeasured.
            if self._failure is not None or closed[0] - opened[0] < performance.window_seconds / 2:
                return
            self._windows.append(self._window(step, opened, closed))

    def _window(
        self,
        concurrency: int,
        opened: tuple[float, dict[str, Any] | None],
        closed: tuple[float, dict[str, Any] | None],
    ) -> dict[str, Any]:
        start, before = opened
        end, after = closed
        seconds = end - start
        with self._lock:
            rows = [
                row
                for finished, row in self._finished
                if start <= finished <= end and row["status"] == "ok"
            ]
        output_tokens = sum(row["completion_tokens"] or 0 for row in rows)
        ttft = [row["ttft_ms"] for row in rows if row["ttft_ms"] is not None]
        rates = [row["decode_tok_s"] for row in rows if row["decode_tok_s"] is not None]
        return {
            "concurrency": concurrency,
            "seconds": seconds,
            "client": {
                "requests": len(rows),
                # Tokens of the requests that finished inside the window. A request straddling
                # an edge is counted whole or not at all, so prefer the server rate when present.
                "output_tokens_per_second": output_tokens / seconds if seconds > 0 else None,
                "ttft_ms_p50": _quantile(ttft, 0.5),
                "ttft_ms_p90": _quantile(ttft, 0.9),
                "request_decode_tokens_per_second_p50": _quantile(rates, 0.5),
            },
            "server": _server_window(before, after, seconds)
            if before is not None and after is not None and seconds > 0
            else None,
        }


def _number(value: Any) -> float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _usage_fields(result: ChatResult) -> dict[str, Any]:
    """Flatten the OpenAI usage block and the server's own per-request statistics.

    NInfer reports them inside the usage block, llama.cpp in a `timings` block beside it. The
    decode rate and the draft counts mean the same in both; time to first token and the
    reasoning token count have no llama.cpp counterpart and stay absent for it.
    """
    usage = result.usage
    completion = usage.get("completion_tokens_details")
    completion = completion if isinstance(completion, dict) else {}
    prompt = usage.get("prompt_tokens_details")
    ninfer = prompt.get("ninfer") if isinstance(prompt, dict) else None
    ninfer = ninfer if isinstance(ninfer, dict) else {}
    decode = ninfer.get("decode") if isinstance(ninfer.get("decode"), dict) else {}
    timings = result.timings
    accepted = _number(completion.get("accepted_prediction_tokens"))
    rejected = _number(completion.get("rejected_prediction_tokens"))
    drafted = _number(timings.get("draft_n"))
    if accepted is None and drafted is not None:
        accepted = _number(timings.get("draft_n_accepted"))
        rejected = drafted - accepted if accepted is not None else None
    decode_rate = _number(decode.get("tok_s"))
    return {
        "finish_reason": result.finish_reason,
        "elapsed_seconds": result.elapsed_seconds,
        "prompt_tokens": _number(usage.get("prompt_tokens")),
        "completion_tokens": _number(usage.get("completion_tokens")),
        "reasoning_tokens": _number(completion.get("reasoning_tokens")),
        "accepted_prediction_tokens": accepted,
        "rejected_prediction_tokens": rejected,
        "ttft_ms": _number(ninfer.get("ttft_ms")),
        "decode_tok_s": decode_rate
        if decode_rate is not None
        else _number(timings.get("predicted_per_second")),
        "recovery": ninfer.get("recovery") if isinstance(ninfer.get("recovery"), dict) else None,
    }
