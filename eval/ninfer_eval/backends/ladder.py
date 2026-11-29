"""Coordinator backend for the ladder benchmark (see `ninfer_eval.ladder`)."""

from __future__ import annotations

import math
import time
from pathlib import Path

from ..config import ConfigError, JobConfig
from ..events import EventSink, RunEvent
from ..ladder.client import ChatClient
from ..ladder.runner import LadderRunner
from ..ladder.spec import LadderSpec, parse_spec
from ..ladder.stats import identity_draw, macro_accuracy
from ..ladder.store import TRIALS_FILE, item_scores, load_trials
from ..ladder.tasks import ExternalFamily, ExternalSetError
from ..result import DatasetResult, ResultCounts
from ..secrets import ResolvedTarget
from .base import BackendRun, RunContext, WorkPlan


def _spec(job: JobConfig) -> LadderSpec:
    # External-set paths are relative to the working directory, like `runtime.runs_dir`, so a
    # resumed run, whose configuration is read back from its run directory, resolves the same
    # files.
    return parse_spec(job, Path.cwd())


class LadderBackend:
    name = "ladder"

    def validate(
        self, job: JobConfig, target: ResolvedTarget | None, for_run: bool = False
    ) -> None:
        if target is None:
            raise ConfigError(f"ladder job {job.id} requires a target")
        if target.config.protocol != "openai_chat":
            raise ConfigError(f"ladder job {job.id} requires an openai_chat target")
        spec = _spec(job)
        concurrency = job.max_concurrency or target.config.max_concurrency
        if any(step >= concurrency for step in spec.performance.concurrency):
            raise ConfigError(
                f"ladder job {job.id}: performance.concurrency lists steps below the job's own "
                f"concurrency of {concurrency}, which is always measured last"
            )
        if for_run:
            for family in spec.families:
                if family.path is not None:
                    try:
                        ExternalFamily(family.name, family.path).items()
                    except ExternalSetError as exc:
                        raise ConfigError(f"ladder job {job.id}: {exc}") from exc

    def plan(self, job: JobConfig, target: ResolvedTarget | None) -> WorkPlan:
        del target
        spec = _spec(job)
        main = 0
        unknown = False
        for family in spec.families:
            if family.items is not None:
                main += family.items
            elif family.path is not None and family.path.exists():
                main += len(ExternalFamily(family.name, family.path).items())
            else:
                unknown = True
        placing = [f.name for f in spec.families if not f.external and f.levels is None]
        probe = len(placing) * len(spec.placement.probe_levels) * spec.placement.items_per_level
        warnings = []
        if placing:
            warnings.append(
                f"placement probes {', '.join(placing)} with at least {probe} trials and adds "
                "more for a family the reference arm solves at its highest probed level"
            )
        if spec.racing.enabled:
            warnings.append("racing drops arms that fall behind, so the total is an upper bound")
        if spec.max_wall_seconds is not None:
            warnings.append(f"the job stops dispatching after {spec.max_wall_seconds:.0f} s")
        return WorkPlan(
            total=None if unknown else main * len(spec.arms) + probe,
            unit="trials",
            subsets=tuple(family.name for family in spec.families),
            supports_resume=True,
            warnings=tuple(warnings),
        )

    def run(self, context: RunContext, events: EventSink) -> BackendRun:
        if context.target is None:
            raise ConfigError(f"ladder job {context.job.id} requires a target")
        started = time.monotonic()

        def progress(phase: str, completed: int, total: int) -> None:
            events.emit(
                RunEvent(
                    kind="progress",
                    run_id=context.run_id,
                    job_id=context.job.id,
                    phase=phase,
                    completed=completed,
                    total=total,
                    unit="trials",
                    message=f"ladder {phase}",
                )
            )

        spec = _spec(context.job)
        runner = LadderRunner(
            spec=spec,
            client=ChatClient(context.target),
            job_dir=context.job_dir,
            concurrency=context.granted_concurrency,
            cancel=context.cancel_event,
            retention=context.sample_retention,
            progress=progress,
        )
        runner.run()
        artifacts = sorted(path for path in context.job_dir.iterdir() if path.is_file())
        return BackendRun(
            started,
            time.monotonic(),
            {"spec": spec, "budget_exhausted": runner.budget_exhausted},
            artifacts,
        )

    def normalize(self, context: RunContext, run: BackendRun) -> DatasetResult:
        spec: LadderSpec = run.raw_result["spec"]
        rows = list(load_trials(context.job_dir / TRIALS_FILE).values())
        main = [row for row in rows if row["stage"] == "main"]
        scores = item_scores(rows, [arm.id for arm in spec.arms])
        whole = identity_draw(scores)
        metrics: dict[str, float] = {}
        for arm in spec.arms:
            accuracy = macro_accuracy(scores, arm.id, whole)
            if not math.isnan(accuracy):
                metrics[f"accuracy/{arm.id}"] = accuracy
        primary = f"accuracy/{spec.reference_arm}"
        return DatasetResult(
            job_id=context.job.id,
            backend=self.name,
            dataset=context.job.dataset,
            # A job stopped by its time budget is partial: `resume` continues it from the
            # trial log for another budget.
            status="partial" if run.raw_result["budget_exhausted"] else "completed",
            primary_metric=primary if primary in metrics else None,
            metrics=metrics,
            counts=ResultCounts(
                planned=context.plan.total,
                completed=sum(1 for row in rows if row["status"] == "ok"),
                scored=sum(1 for row in main if row["status"] == "ok"),
                failed=sum(1 for row in rows if row["status"] != "ok"),
            ),
            duration_seconds=run.duration_seconds,
            artifacts=[
                str(path.relative_to(context.job_dir.parent.parent)) for path in run.artifacts
            ],
        )
