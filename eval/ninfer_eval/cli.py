from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table

from .backends.base import BackendDependencyError
from .backends.registry import backend_names
from .config import ConfigError, load_config
from .coordinator import Coordinator, load_resume_config, plan_suite, validate_suite
from .ladder.pin import pin_suite
from .ladder.report import (
    ReportError,
    build_report,
    find_job_dir,
    load_job,
    render_markdown,
    write_report,
)
from .ladder.tasks import LADDER_FAMILIES, make_item
from .result import load_summary

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_PREFLIGHT = 3
EXIT_PARTIAL = 4
EXIT_FAILED = 5
EXIT_CANCELLED = 6


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ninfer-eval", description="Run repository-local model capability evaluations"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser(
        "validate", help="validate configuration and installed backend dependencies"
    )
    validate.add_argument("--config", required=True)
    validate.add_argument("--suite")

    plan = sub.add_parser("plan", help="show work, prerequisites, and expected sample counts")
    plan.add_argument("--config", required=True)
    plan.add_argument("--suite", required=True)
    plan.add_argument(
        "--check-runtime",
        action="store_true",
        help="also resolve keys and installed packages",
    )

    run = sub.add_parser("run", help="run one configured suite")
    run.add_argument("--config", required=True)
    run.add_argument("--suite", required=True)

    status = sub.add_parser("status", help="show persisted run state")
    status.add_argument("--run", required=True)

    resume = sub.add_parser("resume", help="resume an interrupted compatible run")
    resume.add_argument("--run", required=True)

    summarize = sub.add_parser("summarize", help="show the normalized run summary")
    summarize.add_argument("--run", required=True)

    sub.add_parser("list-backends", help="list registered evaluation backends")

    report = sub.add_parser(
        "ladder-report", help="analyze one or more ladder jobs and recommend a temperature"
    )
    report.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="[LABEL=]DIR",
        help="run or job directory; repeat to join jobs from other servers or models",
    )
    report.add_argument("--job", help="job id when a run directory holds several ladder jobs")
    report.add_argument("--baseline", help="arm every other arm is compared with")
    report.add_argument(
        "--delta",
        type=float,
        default=0.02,
        help="accuracy margin inside which an arm counts as tied with the best (default 0.02)",
    )
    report.add_argument("--replicates", type=int, default=1000, help="bootstrap replicates")
    report.add_argument(
        "--joint-sweep",
        action="store_true",
        help="rank the temperature arms of all jobs as one sweep, for one model's sweep run as "
        "several jobs on shared items",
    )
    report.add_argument("--output", help="report directory (default: <first job>/report)")

    pin = sub.add_parser(
        "ladder-pin",
        help="write a configuration whose suite runs the levels another ladder job ran",
    )
    pin.add_argument("--config", required=True)
    pin.add_argument("--suite", required=True, help="suite whose unplaced families are pinned")
    pin.add_argument(
        "--from-run", required=True, metavar="DIR", help="run or job directory to take levels from"
    )
    pin.add_argument("--job", help="job id when the run directory holds several ladder jobs")
    pin.add_argument("--output", required=True, help="configuration file to write")

    items = sub.add_parser("ladder-items", help="print generated ladder items and their answers")
    items.add_argument("--family", required=True, choices=sorted(LADDER_FAMILIES))
    items.add_argument("--level", type=int, required=True)
    items.add_argument("--count", type=int, default=1)
    items.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    console = Console()
    try:
        if args.command == "list-backends":
            for name in backend_names():
                console.print(name)
            return EXIT_OK
        if args.command == "status":
            return _show_json(Path(args.run) / "state.json", console)
        if args.command == "summarize":
            payload = load_summary(Path(args.run))
            console.print_json(data=payload)
            return _status_exit(payload.get("status"))
        if args.command == "ladder-report":
            return _ladder_report(args, console)
        if args.command == "ladder-pin":
            pinned = pin_suite(
                Path(args.config),
                args.suite,
                find_job_dir(Path(args.from_run).resolve(), args.job),
            )
            Path(args.output).write_text(
                yaml.safe_dump(pinned, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
            return EXIT_OK
        if args.command == "ladder-items":
            if args.level < 1 or args.count < 1:
                raise ConfigError("--level and --count must be positive")
            for index in range(args.count):
                item = make_item(LADDER_FAMILIES[args.family], args.seed, args.level, index)
                # Plain writes: a console would re-wrap the prompt at the terminal width.
                sys.stdout.write(
                    f"--- {item.item_id}\n{item.prompt}\nreference: {json.dumps(item.payload)}\n"
                )
            return EXIT_OK
        if args.command == "resume":
            run_dir = Path(args.run).resolve()
            config, suite = load_resume_config(run_dir)
            return _run(config, suite, console, resume_dir=run_dir)

        config = load_config(args.config)
        if args.command == "validate":
            suites = [args.suite] if args.suite else sorted(config.suites)
            for suite in suites:
                validate_suite(config, suite, for_run=True)
                console.print(f"[green]valid[/green] {suite}")
            return EXIT_OK
        if args.command == "plan":
            plans = plan_suite(config, args.suite, for_run=args.check_runtime)
            _show_plan(plans, console)
            return EXIT_OK
        if args.command == "run":
            return _run(config, args.suite, console)
        raise AssertionError(f"unhandled command: {args.command}")
    except BackendDependencyError as exc:
        _print_stderr(f"[red]dependency error:[/red] {exc}")
        return EXIT_PREFLIGHT
    except (ConfigError, ReportError) as exc:
        _print_stderr(f"[red]configuration error:[/red] {exc}")
        return EXIT_CONFIG
    except (ImportError, PackageNotFoundError) as exc:
        _print_stderr(f"[red]dependency error:[/red] {exc}")
        return EXIT_PREFLIGHT
    except FileNotFoundError as exc:
        _print_stderr(f"[red]not found:[/red] {exc}")
        return EXIT_FAILED
    except KeyboardInterrupt:
        _print_stderr("[yellow]cancelled[/yellow]")
        return EXIT_CANCELLED
    except Exception as exc:
        _print_stderr(f"[red]error:[/red] {exc}")
        return EXIT_FAILED


def _run(config, suite: str, console: Console, resume_dir: Path | None = None) -> int:
    cancel = threading.Event()
    old_handler = signal.getsignal(signal.SIGINT)

    def request_cancel(signum, frame):
        del signum, frame
        if cancel.is_set():
            raise KeyboardInterrupt
        cancel.set()
        _print_stderr(
            "[yellow]cancellation requested; waiting for the active backend to checkpoint[/yellow]"
        )

    signal.signal(signal.SIGINT, request_cancel)
    try:
        coordinator = Coordinator(config, suite, cancel)
        run_dir = coordinator.run(resume_dir=resume_dir)
    finally:
        signal.signal(signal.SIGINT, old_handler)
    # One unwrapped line: scripts read the run directory from it.
    console.print(f"run directory: {run_dir}", soft_wrap=True, markup=False)
    summary = load_summary(run_dir)
    console.print(f"status: {summary['status']}")
    return _status_exit(summary.get("status"))


def _ladder_report(args: argparse.Namespace, console: Console) -> int:
    jobs = []
    for index, entry in enumerate(args.run):
        label, separator, directory = entry.partition("=")
        if not separator:
            label, directory = f"job{index + 1}", entry
        jobs.append(load_job(label, find_job_dir(Path(directory).resolve(), args.job)))
    if len({job.label for job in jobs}) != len(jobs):
        raise ReportError("--run labels must be distinct")
    report = build_report(
        jobs,
        baseline=args.baseline,
        delta=args.delta,
        replicates=args.replicates,
        joint_sweep=args.joint_sweep,
    )
    output = Path(args.output).resolve() if args.output else jobs[0].job_dir / "report"
    write_report(report, output)
    # Plain write: a console would re-wrap the Markdown tables at the terminal width.
    sys.stdout.write(render_markdown(report) + "\n")
    console.print(f"report directory: {output}", soft_wrap=True, markup=False)
    return EXIT_OK


def _show_plan(plans: list[dict], console: Console) -> None:
    table = Table(title="Evaluation plan")
    for column in (
        "Job",
        "Backend",
        "Dataset",
        "Target",
        "Concurrency",
        "Work",
        "Resume",
        "Requirements",
    ):
        table.add_column(column)
    for plan in plans:
        work = f"{plan['total'] if plan['total'] is not None else '?'} {plan['unit']}"
        table.add_row(
            plan["job_id"],
            plan["backend"],
            plan["dataset"],
            plan["target"] or "-",
            str(plan["requested_concurrency"]),
            work,
            "yes" if plan["supports_resume"] else "no",
            ", ".join(plan["requirements"]) or "-",
        )
        for warning in plan["warnings"]:
            console.print(f"[yellow]{plan['job_id']}:[/yellow] {warning}")
    console.print(table)


def _print_stderr(message: str) -> None:
    Console(stderr=True).print(message)


def _show_json(path: Path, console: Console) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    console.print_json(data=payload)
    return _status_exit(payload.get("status"))


def _status_exit(status: str | None) -> int:
    return {
        "completed": EXIT_OK,
        "partial": EXIT_PARTIAL,
        "failed": EXIT_FAILED,
        "cancelled": EXIT_CANCELLED,
        "running": EXIT_OK,
    }.get(status, EXIT_FAILED)


if __name__ == "__main__":
    raise SystemExit(main())
