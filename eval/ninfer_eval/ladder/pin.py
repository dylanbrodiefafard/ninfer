"""Pin a suite's unplaced ladder families to the levels another job ran.

Two jobs are joined item by item only when they run the same levels. A job that places a family
by its own probe chooses its own levels, so a job that must pair with an earlier one takes that
job's levels instead: the ones its configuration listed and the ones its placement chose.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from ..config import ConfigError, load_config
from .runner import PLACEMENT_FILE, SPEC_FILE


def job_levels(job_dir: Path) -> dict[str, list[int]]:
    """Main-stage levels of every procedural family of a ladder job that has them.

    A family the job was still placing when it stopped is absent. Raises ConfigError when
    `job_dir` is not a ladder job directory.
    """
    spec_path = job_dir / SPEC_FILE
    if not spec_path.exists():
        raise ConfigError(f"{job_dir} is not a ladder job directory")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    placement_path = job_dir / PLACEMENT_FILE
    placement = (
        json.loads(placement_path.read_text(encoding="utf-8")) if placement_path.exists() else {}
    )
    levels = {}
    for family in spec["families"]:
        if family["external"]:
            continue
        if family["levels"] is not None:
            levels[family["name"]] = list(family["levels"])
        elif family["name"] in placement:
            levels[family["name"]] = list(placement[family["name"]]["levels"])
    return levels


def pin_suite(config_path: Path, suite: str, job_dir: Path) -> dict[str, Any]:
    """Return the configuration at `config_path` with `suite`'s unplaced families pinned.

    Every procedural family that a ladder job of the suite leaves to placement receives the
    levels the job in `job_dir` ran; families with explicit levels and external sets are left
    as they are. Raises ConfigError when the configuration or the suite is invalid, or when the
    source job has no levels for a family that needs them.
    """
    if suite not in load_config(config_path).suites:
        raise ConfigError(f"unknown suite: {suite}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = job_levels(job_dir)
    jobs = []
    for job in raw["suites"][suite]["jobs"]:
        if job.get("backend") != "ladder":
            jobs.append(job)
            continue
        families = {}
        for name, configured in job["backend_args"]["families"].items():
            options = configured or {}
            if "path" in options or options.get("levels", "auto") != "auto":
                families[name] = options
                continue
            if name not in source:
                raise ConfigError(
                    f"ladder job {job['id']}: family {name} needs levels, and the job in "
                    f"{job_dir} has none for it"
                )
            families[name] = {**options, "levels": source[name]}
        jobs.append({**job, "backend_args": {**job["backend_args"], "families": families}})
    # The suites of a configuration may share one `families` mapping through a YAML alias, so
    # the pinned suite is rebuilt rather than edited in place.
    return {
        **raw,
        "suites": {**raw["suites"], suite: {**raw["suites"][suite], "jobs": jobs}},
    }
