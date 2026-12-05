"""Validated experiment specification parsed from a `ladder` job's configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import ConfigError, JobConfig
from .tasks import LADDER_FAMILIES

# Request fields an arm or the job's `generation` block may set. `seed` and `stream` are absent
# on purpose: seeds are derived per trial, and responses are read whole for their usage block.
_REQUEST_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "frequency_penalty",
    "presence_penalty",
)
_DEFAULT_MAX_TOKENS = 16384

_BACKEND_ARGS = {
    "seed",
    "families",
    "arms",
    "reference_arm",
    "items_per_family",
    "placement",
    "racing",
    "performance",
    "max_wall_seconds",
}


@dataclass(frozen=True)
class Arm:
    """One sampler setting under comparison: a named set of request-body fields."""

    id: str
    body: dict[str, Any]

    @property
    def temperature(self) -> float | None:
        value = self.body.get("temperature")
        return float(value) if isinstance(value, (int, float)) else None


@dataclass(frozen=True)
class FamilySpec:
    name: str
    # Explicit ladder levels, or None to place them from a probe of the reference arm. Always
    # None for an external set, which has no ladder.
    levels: tuple[int, ...] | None
    # Main-stage item count. For an external set, None means the whole file.
    items: int | None
    # Question file of an external set; None for a procedural family.
    path: Path | None

    @property
    def external(self) -> bool:
        return self.path is not None


@dataclass(frozen=True)
class PlacementSpec:
    items_per_level: int = 6
    probe_levels: tuple[int, ...] = (1, 3, 5, 7, 9, 11)
    # Levels whose fitted success probability lies in this band form the main-stage ladder.
    band_low: float = 0.25
    band_high: float = 0.75
    max_levels: int = 4
    # Probe rounds; each round after the first extends the ladder upward for families the
    # reference arm still solves more often than not at the highest probed level.
    max_rounds: int = 3


@dataclass(frozen=True)
class RacingSpec:
    enabled: bool = False
    # Items per family in one round. Rounds fix the item order whether or not arms are dropped;
    # with racing enabled, an elimination check follows each round.
    round_items: int = 20
    # An arm is dropped when its bootstrap probability of beating the leader falls below this.
    drop_probability: float = 0.02
    min_rounds: int = 2
    protect: tuple[str, ...] = ()


@dataclass(frozen=True)
class PerformanceSpec:
    # Closed-loop client concurrency steps measured in ascending order during the main stage.
    # The job's granted concurrency is always measured last and need not be listed.
    concurrency: tuple[int, ...] = ()
    window_seconds: float = 90.0
    # Time after a step change before its window opens, so the added requests are decoding.
    settle_seconds: float = 15.0


@dataclass(frozen=True)
class LadderSpec:
    seed: int
    families: tuple[FamilySpec, ...]
    arms: tuple[Arm, ...]
    reference_arm: str
    items_per_family: int
    placement: PlacementSpec
    racing: RacingSpec
    performance: PerformanceSpec
    max_wall_seconds: float | None

    def arm(self, arm_id: str) -> Arm:
        for arm in self.arms:
            if arm.id == arm_id:
                return arm
        raise KeyError(arm_id)

    @property
    def needs_placement(self) -> bool:
        return any(not family.external and family.levels is None for family in self.families)


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a mapping")
    return value


def _reject_unknown(data: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"{where} has unknown field(s): {', '.join(unknown)}")


def _positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{where} must be a positive integer")
    return value


def _positive_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"{where} must be a positive number")
    return float(value)


def _probability(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
        raise ConfigError(f"{where} must be a number strictly between 0 and 1")
    return float(value)


def _levels(value: Any, where: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where} must be a non-empty list of positive integers")
    levels = tuple(_positive_int(level, f"{where}[{i}]") for i, level in enumerate(value))
    if len(set(levels)) != len(levels):
        raise ConfigError(f"{where} contains a repeated level")
    return tuple(sorted(levels))


def _request_fields(raw: dict[str, Any], where: str) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for key in _REQUEST_FIELDS:
        if key in raw:
            value = raw[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"{where}.{key} must be a number")
            body[key] = value
    if "stop_seqs" in raw:
        stops = raw["stop_seqs"]
        if not isinstance(stops, list) or not all(isinstance(stop, str) for stop in stops):
            raise ConfigError(f"{where}.stop_seqs must be a list of strings")
        body["stop"] = stops
    body.update(_mapping(raw.get("extra_body", {}), f"{where}.extra_body"))
    return body


def _families(
    raw: Any, items_per_family: int, base_dir: Path, where: str
) -> tuple[FamilySpec, ...]:
    data = _mapping(raw, where)
    if not data:
        raise ConfigError(f"{where} must name at least one family")
    families = []
    for name, options_raw in data.items():
        here = f"{where}.{name}"
        options = _mapping(options_raw or {}, here)
        if "path" in options:
            _reject_unknown(options, {"path", "items"}, here)
            if name in LADDER_FAMILIES:
                raise ConfigError(f"{here}: an external set cannot reuse a procedural family name")
            if not isinstance(options["path"], str) or not options["path"].strip():
                raise ConfigError(f"{here}.path must be a non-empty string")
            path = Path(options["path"])
            families.append(
                FamilySpec(
                    name=name,
                    levels=None,
                    items=_positive_int(options["items"], f"{here}.items")
                    if "items" in options
                    else None,
                    path=path if path.is_absolute() else base_dir / path,
                )
            )
            continue
        _reject_unknown(options, {"levels", "items"}, here)
        if name not in LADDER_FAMILIES:
            raise ConfigError(
                f"{here}: unknown family; procedural families are "
                f"{', '.join(sorted(LADDER_FAMILIES))}, and an external set needs `path`"
            )
        levels = options.get("levels", "auto")
        families.append(
            FamilySpec(
                name=name,
                levels=None if levels == "auto" else _levels(levels, f"{here}.levels"),
                items=_positive_int(options.get("items", items_per_family), f"{here}.items"),
                path=None,
            )
        )
    return tuple(families)


def _arms(raw: Any, defaults: dict[str, Any], where: str) -> tuple[Arm, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"{where} must be a non-empty list")
    arms = []
    for index, arm_raw in enumerate(raw):
        here = f"{where}[{index}]"
        data = _mapping(arm_raw, here)
        _reject_unknown(data, {"id", "extra_body", *_REQUEST_FIELDS}, here)
        arm_id = data.get("id")
        if not isinstance(arm_id, str) or not arm_id.strip():
            raise ConfigError(f"{here}.id must be a non-empty string")
        body = {**defaults, **_request_fields(data, here)}
        body.setdefault("max_tokens", _DEFAULT_MAX_TOKENS)
        arms.append(Arm(id=arm_id, body=body))
    ids = [arm.id for arm in arms]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{where} contains duplicate arm ids")
    return tuple(arms)


def _placement(raw: Any, where: str) -> PlacementSpec:
    data = _mapping(raw or {}, where)
    _reject_unknown(
        data, {"items_per_level", "probe_levels", "band", "max_levels", "max_rounds"}, where
    )
    default = PlacementSpec()
    band = data.get("band", [default.band_low, default.band_high])
    if not isinstance(band, list) or len(band) != 2:
        raise ConfigError(f"{where}.band must be a [low, high] pair")
    low = _probability(band[0], f"{where}.band[0]")
    high = _probability(band[1], f"{where}.band[1]")
    if low >= high:
        raise ConfigError(f"{where}.band must satisfy low < high")
    return PlacementSpec(
        items_per_level=_positive_int(
            data.get("items_per_level", default.items_per_level), f"{where}.items_per_level"
        ),
        probe_levels=_levels(data["probe_levels"], f"{where}.probe_levels")
        if "probe_levels" in data
        else default.probe_levels,
        band_low=low,
        band_high=high,
        max_levels=_positive_int(data.get("max_levels", default.max_levels), f"{where}.max_levels"),
        max_rounds=_positive_int(data.get("max_rounds", default.max_rounds), f"{where}.max_rounds"),
    )


def _racing(raw: Any, arm_ids: set[str], where: str) -> RacingSpec:
    data = _mapping(raw or {}, where)
    _reject_unknown(
        data, {"enabled", "round_items", "drop_probability", "min_rounds", "protect"}, where
    )
    default = RacingSpec()
    enabled = data.get("enabled", default.enabled)
    if not isinstance(enabled, bool):
        raise ConfigError(f"{where}.enabled must be boolean")
    protect = data.get("protect", [])
    if not isinstance(protect, list) or not all(isinstance(arm, str) for arm in protect):
        raise ConfigError(f"{where}.protect must be a list of arm ids")
    unknown = sorted(set(protect) - arm_ids)
    if unknown:
        raise ConfigError(f"{where}.protect names unknown arm(s): {', '.join(unknown)}")
    return RacingSpec(
        enabled=enabled,
        round_items=_positive_int(
            data.get("round_items", default.round_items), f"{where}.round_items"
        ),
        drop_probability=_probability(
            data.get("drop_probability", default.drop_probability), f"{where}.drop_probability"
        ),
        min_rounds=_positive_int(data.get("min_rounds", default.min_rounds), f"{where}.min_rounds"),
        protect=tuple(protect),
    )


def _performance(raw: Any, where: str) -> PerformanceSpec:
    data = _mapping(raw or {}, where)
    _reject_unknown(data, {"concurrency", "window_seconds", "settle_seconds"}, where)
    default = PerformanceSpec()
    concurrency = data.get("concurrency", [])
    if not isinstance(concurrency, list):
        raise ConfigError(f"{where}.concurrency must be a list of positive integers")
    steps = tuple(
        sorted({_positive_int(c, f"{where}.concurrency[{i}]") for i, c in enumerate(concurrency)})
    )
    settle = data.get("settle_seconds", default.settle_seconds)
    if isinstance(settle, bool) or not isinstance(settle, (int, float)) or settle < 0:
        raise ConfigError(f"{where}.settle_seconds must be a non-negative number")
    return PerformanceSpec(
        concurrency=steps,
        window_seconds=_positive_number(
            data.get("window_seconds", default.window_seconds), f"{where}.window_seconds"
        ),
        settle_seconds=float(settle),
    )


def parse_spec(job: JobConfig, base_dir: Path) -> LadderSpec:
    """Build the experiment specification of a `ladder` job.

    `base_dir` resolves relative external-set paths. Raises ConfigError on any invalid field.
    """
    where = f"ladder job {job.id}"
    if job.limit is not None or job.repeats != 1:
        raise ConfigError(
            f"{where}: `limit` and `repeats` do not apply; use backend_args.items_per_family"
        )
    for key in ("seed", "stream", "parallel_tool_calls"):
        if key in job.generation:
            raise ConfigError(f"{where}: generation.{key} is not supported by the ladder backend")
    args = job.backend_args
    _reject_unknown(args, _BACKEND_ARGS, f"{where} backend_args")
    seed = args.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigError(f"{where} backend_args.seed must be a non-negative integer")
    items_per_family = _positive_int(
        args.get("items_per_family", 120), f"{where} backend_args.items_per_family"
    )
    defaults = _request_fields(job.generation, f"{where} generation")
    arms = _arms(args.get("arms"), defaults, f"{where} backend_args.arms")
    arm_ids = {arm.id for arm in arms}
    reference = args.get("reference_arm", arms[0].id)
    if reference not in arm_ids:
        raise ConfigError(f"{where} backend_args.reference_arm names unknown arm {reference!r}")
    max_wall = args.get("max_wall_seconds")
    if max_wall is not None:
        max_wall = _positive_number(max_wall, f"{where} backend_args.max_wall_seconds")
    return LadderSpec(
        seed=seed,
        families=_families(
            args.get("families"), items_per_family, base_dir, f"{where} backend_args.families"
        ),
        arms=arms,
        reference_arm=reference,
        items_per_family=items_per_family,
        placement=_placement(args.get("placement"), f"{where} backend_args.placement"),
        racing=_racing(args.get("racing"), arm_ids, f"{where} backend_args.racing"),
        performance=_performance(args.get("performance"), f"{where} backend_args.performance"),
        max_wall_seconds=max_wall,
    )
