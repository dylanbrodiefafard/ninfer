import io
import json
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ladder_fake_server import FakeModel, FakeServer

from ninfer_eval.cli import main
from ninfer_eval.config import ConfigError, load_config
from ninfer_eval.coordinator import Coordinator, validate_suite
from ninfer_eval.ladder.report import (
    ReportError,
    build_report,
    find_job_dir,
    load_job,
    render_markdown,
)

ARMS = """
            - {id: t06, temperature: 0.6}
            - {id: t12, temperature: 1.2}
            - {id: t24, temperature: 2.4}
"""


def write_config(root: Path, base_url: str, body: str, concurrency: int = 8) -> Path:
    path = root / "ladder.yaml"
    path.write_text(
        f"""
schema_version: 1
targets:
  api:
    protocol: openai_chat
    base_url: {base_url}
    model: fake
    max_concurrency: {concurrency}
    request:
      retries: 0
suites:
  s:
    jobs:
      - id: sweep
        backend: ladder
        dataset: core
        target: api
        generation:
          max_tokens: 4096
          extra_body: {{thinking_token_budget: 2048}}
        backend_args:
{body}
runtime:
  runs_dir: {root / "runs"}
  progress:
    enabled: false
""",
        encoding="utf-8",
    )
    return path


def run_suite(config_path: Path, resume: Path | None = None) -> tuple[Path, dict]:
    run_dir = Coordinator(load_config(config_path), "s").run(resume_dir=resume)
    return run_dir, json.loads((run_dir / "summary.json").read_text())["results"][0]


def trials(run_dir: Path) -> list[dict]:
    lines = (run_dir / "backends" / "sweep" / "trials.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


class LadderBackendTest(unittest.TestCase):
    def test_placement_racing_and_report_recover_the_planted_model(self):
        # Requests take real time, as they do against a model, so an elimination decided at
        # the end of one round takes effect while later rounds are still being dispatched.
        model = FakeModel(
            level_50=5.0, slope=1.2, best_temperature=1.2, penalty=3.0, latency_seconds=0.03
        )
        body = f"""
          seed: 7
          families: {{mult: {{}}}}
          items_per_family: 240
          reference_arm: t12
          arms: {ARMS}
          racing: {{enabled: true, round_items: 40}}
"""
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            run_dir, result = run_suite(write_config(Path(tmp), server.base_url, body))
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["primary_metric"], "accuracy/t12")
            job = load_job("fake", find_job_dir(run_dir, None))
            placed = job.placement["mult"]
            self.assertEqual(placed["status"], "placed")
            self.assertAlmostEqual(placed["level_50"], 5.0, delta=0.6)
            self.assertIn(5, placed["levels"])

            # Both off-optimum arms are 3 * ln(2)^2 = 1.44 logits worse and must be dropped
            # before they consume their full item count.
            dropped = {event["arm"] for event in job.racing}
            self.assertEqual(dropped, {"t06", "t24"})
            main_rows = [row for row in job.rows if row["stage"] == "main"]
            self.assertEqual(sum(row["arm"] == "t12" for row in main_rows), 240)
            self.assertLess(sum(row["arm"] == "t06" for row in main_rows), 240)

            report = build_report([job], replicates=300)
            sweep = report["temperature"]["fake"]
            self.assertEqual(sweep["best_observed"], "t12")
            self.assertEqual(sweep["recommended"], "t12")
            self.assertEqual(sweep["plateau"], ["t12"])
            self.assertAlmostEqual(sweep["fitted_optimum"]["temperature"], 1.2, delta=0.25)
            for row in report["comparisons"]:
                self.assertLess(row["high"], 0.0)
            reference = next(arm for arm in report["arms"] if arm["arm"] == "t12")
            self.assertEqual(reference["mean_completion_tokens"], 100)
            self.assertAlmostEqual(reference["draft_acceptance"], 0.75)

            # Every request carries the arm's body, the shared defaults, and a derived seed.
            request = model.requests[0]
            self.assertEqual(request["max_tokens"], 4096)
            self.assertEqual(request["thinking_token_budget"], 2048)
            self.assertIn(request["temperature"], (0.6, 1.2, 2.4))
            self.assertIsInstance(request["seed"], int)
            # The default sample retention keeps each transcript in the trial log.
            self.assertEqual(trials(run_dir)[0]["reasoning"], "thinking")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                status = main(["ladder-report", "--run", str(run_dir), "--replicates", "200"])
            self.assertEqual(status, 0)
            self.assertIn("**Recommended: `t12`**", stdout.getvalue())
            written = json.loads((job.job_dir / "report" / "report.json").read_text())
            self.assertEqual(written["temperature"]["job1"]["recommended"], "t12")

    def test_concurrency_steps_are_measured_from_server_counters(self):
        model = FakeModel(latency_seconds=0.02)
        body = """
          families: {mult: {levels: [4, 5]}}
          items_per_family: 400
          arms: [{id: only, temperature: 1.0}]
          performance: {concurrency: [1, 2], window_seconds: 0.5, settle_seconds: 0.1}
"""
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            run_dir, _ = run_suite(write_config(Path(tmp), server.base_url, body, concurrency=4))
            windows = load_job("fake", find_job_dir(run_dir, None)).windows
            self.assertEqual([window["concurrency"] for window in windows], [1, 2, 4])
            rates = [window["server"]["decode_tokens_per_second"] for window in windows]
            # The stand-in serves 100 tokens per 20 ms request, so the rate scales with the
            # number of requests in flight: about 5,000 tokens/s per lane.
            for lanes, rate in zip((1, 2, 4), rates, strict=True):
                self.assertAlmostEqual(rate / lanes, 5000, delta=1500)
            self.assertEqual(model.peak_in_flight, 4)
            self.assertEqual({row["concurrency"] for row in trials(run_dir)}, {1, 2, 4})

    def test_resume_requests_only_missing_trials(self):
        body = """
          families: {mult: {levels: [4, 5]}}
          items_per_family: 30
          arms: [{id: a, temperature: 1.0}, {id: b, temperature: 1.4}]
"""
        with tempfile.TemporaryDirectory() as tmp, FakeServer(FakeModel()) as server:
            config = write_config(Path(tmp), server.base_url, body)
            run_dir, _ = run_suite(config)
            self.assertEqual(len(server.model.requests), 60)
            log = run_dir / "backends" / "sweep" / "trials.jsonl"
            lines = log.read_text().splitlines()
            log.write_text("\n".join(lines[:45]) + "\n")
            state = json.loads((run_dir / "state.json").read_text())
            state["jobs"]["sweep"]["status"] = "pending"
            (run_dir / "state.json").write_text(json.dumps(state))
            _, result = run_suite(config, resume=run_dir)
            self.assertEqual(len(server.model.requests), 75)
            self.assertEqual(result["counts"]["completed"], 60)
            self.assertEqual(len({row["key"] for row in trials(run_dir)}), 60)

    def test_time_budget_ends_the_job_partial_and_resume_continues_it(self):
        body = """
          families: {mult: {levels: [4, 5]}}
          items_per_family: 300
          arms: [{id: a, temperature: 1.0}]
          max_wall_seconds: 0.4
"""
        model = FakeModel(latency_seconds=0.02)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            config = write_config(Path(tmp), server.base_url, body)
            run_dir, first = run_suite(config)
            self.assertEqual(first["status"], "partial")
            done = first["counts"]["completed"]
            self.assertTrue(0 < done < 300)
            _, second = run_suite(config, resume=run_dir)
            self.assertGreater(second["counts"]["completed"], done)
            # Nothing completed in the first session is requested again.
            self.assertEqual(len(model.requests), second["counts"]["completed"])

    def test_placement_spread_over_sessions_reaches_the_uninterrupted_levels(self):
        # Seed 6 with the 50% level at 11 is a case in which the refinement's extra items at
        # the top probe level, 11, are solved at least half the time where the probe's were
        # not; a probe decision that saw them would probe further up and move the band.
        body = """
          seed: 6
          families: {{mult: {{}}}}
          items_per_family: 20
          arms: [{{id: t12, temperature: 1.2}}]
{budget}"""
        model = FakeModel(level_50=11.0, latency_seconds=0.02)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            root = Path(tmp)
            (root / "whole").mkdir()
            (root / "sessions").mkdir()
            whole_dir, _ = run_suite(
                write_config(root / "whole", server.base_url, body.format(budget=""))
            )
            whole = load_job("whole", find_job_dir(whole_dir, None))

            config = write_config(
                root / "sessions",
                server.base_url,
                body.format(budget="          max_wall_seconds: 0.05\n"),
            )
            run_dir, result = run_suite(config)
            job_dir = find_job_dir(run_dir, None)
            # The first session ends inside the probe: no levels are recorded for it.
            self.assertEqual(result["status"], "partial")
            self.assertFalse((job_dir / "placement.json").exists())
            for _ in range(200):
                if result["status"] == "completed":
                    break
                _, result = run_suite(config, resume=run_dir)
            self.assertEqual(result["status"], "completed")

            sessions = load_job("sessions", job_dir)
            self.assertEqual(sessions.placement, whole.placement)
            main_levels = {row["level"] for row in sessions.rows if row["stage"] == "main"}
            self.assertEqual(main_levels, set(whole.placement["mult"]["levels"]))

    def test_failed_placement_trial_holds_placement_until_a_resume_retries_it(self):
        body = """
          seed: 6
          families: {mult: {}}
          items_per_family: 20
          arms: [{id: t12, temperature: 1.2}]
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "whole").mkdir()
            (root / "failing").mkdir()
            with FakeServer(FakeModel(level_50=11.0)) as server:
                whole_dir, _ = run_suite(write_config(root / "whole", server.base_url, body))
            whole = load_job("whole", find_job_dir(whole_dir, None))

            # The first two placement trials fail; the session places nothing and runs no
            # main-stage trial, and a resume retries them and places as the whole job did.
            with FakeServer(FakeModel(level_50=11.0, fail_requests=2)) as server:
                config = write_config(root / "failing", server.base_url, body)
                run_dir, first = run_suite(config)
                job_dir = find_job_dir(run_dir, None)
                self.assertEqual(first["status"], "partial")
                self.assertFalse((job_dir / "placement.json").exists())
                self.assertFalse(any(row["stage"] == "main" for row in trials(run_dir)))
                _, second = run_suite(config, resume=run_dir)
            self.assertEqual(second["status"], "completed")
            self.assertEqual(load_job("failing", job_dir).placement, whole.placement)

    def test_rejected_request_body_fails_the_job_at_once(self):
        body = """
          families: {mult: {levels: [4]}}
          items_per_family: 50
          arms: [{id: a, temperature: 1.0}]
"""
        with tempfile.TemporaryDirectory() as tmp, FakeServer(FakeModel(reject=True)) as server:
            _, result = run_suite(write_config(Path(tmp), server.base_url, body))
            self.assertEqual(result["status"], "failed")
            self.assertIn("rejected a request", result["error"])
            self.assertIn("unknown_parameter", result["error"])

    def test_server_with_fewer_lanes_than_the_job_is_refused(self):
        body = """
          families: {mult: {levels: [4]}}
          arms: [{id: a, temperature: 1.0}]
"""
        model = FakeModel(max_concurrency=2)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            _, result = run_suite(write_config(Path(tmp), server.base_url, body))
            self.assertEqual(result["status"], "failed")
            self.assertIn("--max-concurrency 8", result["error"])
            self.assertEqual(model.requests, [])

    def test_cancel_interrupts_requests_that_are_still_generating(self):
        body = """
          families: {mult: {levels: [4]}}
          items_per_family: 400
          arms: [{id: a, temperature: 1.0}]
"""
        # Each request would take far longer than the test allows, as a long generation does.
        model = FakeModel(latency_seconds=30.0)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            config = load_config(write_config(Path(tmp), server.base_url, body))
            cancel = threading.Event()
            cancelled_at = []

            def cancel_once_every_lane_is_busy():
                while model.in_flight < 8:
                    time.sleep(0.01)
                cancelled_at.append(time.monotonic())
                cancel.set()

            threading.Thread(target=cancel_once_every_lane_is_busy, daemon=True).start()
            run_dir = Coordinator(config, "s", cancel).run()
            self.assertLess(time.monotonic() - cancelled_at[0], 5.0)
            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["status"], "cancelled")
            self.assertEqual(len(model.requests), 8)

    def test_cancelled_job_keeps_its_open_performance_window(self):
        body = """
          families: {mult: {levels: [4]}}
          items_per_family: 2000
          arms: [{id: a, temperature: 1.0}]
          performance: {window_seconds: 0.4, settle_seconds: 0.05}
"""
        model = FakeModel(latency_seconds=0.02)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            config = load_config(write_config(Path(tmp), server.base_url, body))
            cancel = threading.Event()
            threading.Timer(1.5, cancel.set).start()
            run_dir = Coordinator(config, "s", cancel).run()
            windows = load_job("fake", find_job_dir(run_dir, None)).windows
            self.assertEqual([window["concurrency"] for window in windows], [8])
            self.assertGreater(windows[0]["seconds"], 0.4)
            self.assertAlmostEqual(
                windows[0]["server"]["decode_tokens_per_second"] / 8, 5000, delta=1500
            )

    def test_item_order_does_not_depend_on_racing(self):
        orders = []
        for racing in ("true", "false"):
            body = f"""
          seed: 9
          families: {{mult: {{levels: [4, 5]}}}}
          items_per_family: 30
          arms: [{{id: a, temperature: 1.0}}, {{id: b, temperature: 1.4}}]
          racing: {{enabled: {racing}, round_items: 10}}
"""
            with tempfile.TemporaryDirectory() as tmp, FakeServer(FakeModel()) as server:
                config = write_config(Path(tmp), server.base_url, body, concurrency=1)
                run_dir, _ = run_suite(config)
                # One lane issues trials in order, so the log order is the item order.
                orders.append(list(dict.fromkeys(row["item"] for row in trials(run_dir))))
        self.assertEqual(len(orders[0]), 30)
        self.assertEqual(orders[0], orders[1])

    def test_greedy_arm_is_ranked_but_left_out_of_the_temperature_fit(self):
        body = """
          families: {mult: {levels: [4, 5, 6]}}
          items_per_family: 90
          arms:
            - {id: greedy, temperature: 0}
            - {id: t10, temperature: 1.0}
            - {id: t20, temperature: 2.0}
"""
        model = FakeModel(level_50=5.0, best_temperature=1.0)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            run_dir, _ = run_suite(write_config(Path(tmp), server.base_url, body))
            report = build_report([load_job("fake", find_job_dir(run_dir, None))], replicates=200)
            sweep = report["temperature"]["fake"]
            self.assertEqual(sweep["arms"], ["greedy", "t10", "t20"])
            self.assertEqual(sweep["best_observed"], "t10")
            # Two sampled arms cannot carry a curve; the ranking still covers all three.
            self.assertIsNone(sweep["fitted_optimum"])
            self.assertIn("greedy", render_markdown(report))

    def test_single_temperature_jobs_form_one_sweep_when_joined(self):
        # One job per temperature, all on the same items, as a sweep run one temperature at a
        # time; one of them stops early, as a cut campaign leaves it.
        model = FakeModel(level_50=5.0, best_temperature=1.2, penalty=3.0)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            jobs = []
            for arm, temperature, items in (
                ("t06", 0.6, 200),
                ("t12", 1.2, 300),
                ("t24", 2.4, 300),
            ):
                root = Path(tmp) / arm
                root.mkdir()
                body = f"""
          seed: 4
          families: {{mult: {{levels: [4, 5, 6]}}}}
          items_per_family: {items}
          arms: [{{id: {arm}, temperature: {temperature}}}]
"""
                run_dir, _ = run_suite(write_config(root, server.base_url, body))
                jobs.append(load_job(arm, find_job_dir(run_dir, None)))

            separate = build_report(jobs, baseline="t12:t12", replicates=200)
            self.assertEqual(separate["temperature"], {})

            report = build_report(jobs, baseline="t12:t12", replicates=200, joint_sweep=True)
            sweep = report["temperature"]["all jobs"]
            self.assertEqual(sweep["arms"], ["t06:t06", "t12:t12", "t24:t24"])
            self.assertEqual(sweep["best_observed"], "t12:t12")
            self.assertEqual(sweep["recommended"], "t12:t12")
            versus = {row["arm"]: row for row in sweep["versus_best"]}
            # The early-stopped job is compared on the items it shares with the best one.
            self.assertEqual(versus["t06:t06"]["common_items"], 200)
            self.assertEqual(versus["t24:t24"]["common_items"], 300)

    def test_cancel_set_before_the_job_starts_sends_no_request(self):
        body = """
          families: {mult: {levels: [4]}}
          arms: [{id: a, temperature: 1.0}]
"""
        model = FakeModel(latency_seconds=30.0)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            config = load_config(write_config(Path(tmp), server.base_url, body))
            cancel = threading.Event()
            cancel.set()
            run_dir = Coordinator(config, "s", cancel).run()
            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["status"], "cancelled")
            self.assertEqual(model.requests, [])

    def test_jobs_from_two_servers_join_on_identical_items(self):
        body = """
          seed: 3
          families: {mult: {levels: [4, 5, 6]}}
          items_per_family: 150
          arms: [{id: arm, temperature: 1.0}]
"""
        with tempfile.TemporaryDirectory() as tmp:
            jobs = []
            for label, level_50 in (("weak", 4.0), ("strong", 6.0)):
                root = Path(tmp) / label
                root.mkdir()
                with FakeServer(FakeModel(level_50=level_50, best_temperature=1.0)) as server:
                    run_dir, _ = run_suite(write_config(root, server.base_url, body))
                jobs.append(load_job(label, find_job_dir(run_dir, None)))
            report = build_report(jobs, baseline="weak:arm", replicates=300)
            versus = report["comparisons"][0]
            self.assertEqual((versus["arm"], versus["common_items"]), ("strong:arm", 150))
            self.assertGreater(versus["low"], 0.2)
            # The stand-in spends 100 output tokens on every request.
            self.assertEqual(versus["token_ratio"], 1.0)
            ladder = report["ladders"]["mult"]
            self.assertAlmostEqual(ladder["weak:arm"]["level_50"], 4.0, delta=0.5)
            self.assertAlmostEqual(ladder["strong:arm"]["level_50"], 6.0, delta=0.5)

            # One item id with different text in two jobs cannot be joined.
            for row in jobs[1].rows:
                row["digest"] = "0" * 16
            with self.assertRaises(ReportError):
                build_report(jobs)

    def test_llama_cpp_statistics_reach_the_report(self):
        # llama-server has no `/metrics.json`, reports a request's decode rate and draft counts
        # in a `timings` block, and does not count reasoning tokens.
        body = """
          families: {mult: {levels: [4, 5]}}
          items_per_family: 20
          arms: [{id: only, temperature: 1.0}]
"""
        model = FakeModel(llama_cpp=True)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            run_dir, _ = run_suite(write_config(Path(tmp), server.base_url, body))
            job = load_job("llama", find_job_dir(run_dir, None))
            self.assertEqual(job.server, {"metrics": False})
            (arm,) = build_report([job], replicates=50)["arms"]
            self.assertEqual(arm["request_decode_tokens_per_second"], 60.0)
            self.assertAlmostEqual(arm["draft_acceptance"], 60 / 90)
            self.assertIsNone(arm["mean_reasoning_tokens"])
            self.assertIsNone(arm["reasoning_cap_rate"])

    def test_pinned_suite_runs_the_levels_another_job_placed(self):
        config_text = """
schema_version: 1
targets:
  api:
    protocol: openai_chat
    base_url: {base_url}
    model: fake
    max_concurrency: 8
    request:
      retries: 0
suites:
  first:
    jobs:
      - id: first
        backend: ladder
        dataset: core
        target: api
        backend_args:
          seed: 5
          families: &families {{mult: {{}}}}
          items_per_family: 40
          arms: [{{id: a, temperature: 1.0}}]
  second:
    jobs:
      - id: second
        backend: ladder
        dataset: core
        target: api
        backend_args:
          seed: 5
          families: *families
          items_per_family: 40
          arms: [{{id: b, temperature: 1.0}}]
runtime:
  runs_dir: {runs}
  progress:
    enabled: false
"""
        model = FakeModel(level_50=5.0, best_temperature=1.0)
        with tempfile.TemporaryDirectory() as tmp, FakeServer(model) as server:
            root = Path(tmp)
            config = root / "ladder.yaml"
            config.write_text(
                config_text.format(base_url=server.base_url, runs=root / "runs"), encoding="utf-8"
            )
            first_run = Coordinator(load_config(config), "first").run()
            first = load_job("first", find_job_dir(first_run, None))
            placed = first.placement["mult"]["levels"]

            pinned = root / "pinned.yaml"
            self.assertEqual(
                main(
                    [
                        "ladder-pin",
                        "--config",
                        str(config),
                        "--suite",
                        "second",
                        "--from-run",
                        str(first_run),
                        "--output",
                        str(pinned),
                    ]
                ),
                0,
            )
            pinned_config = load_config(pinned)
            families = [
                suite.jobs[0].backend_args["families"]
                for suite in (pinned_config.suites["first"], pinned_config.suites["second"])
            ]
            self.assertEqual(families, [{"mult": {}}, {"mult": {"levels": placed}}])

            # The pinned job probes nothing and issues the items the first job ran.
            second_run = Coordinator(pinned_config, "second").run()
            second = load_job("second", find_job_dir(second_run, None))
            self.assertEqual(second.placement, {})
            report = build_report([first, second], baseline="first:a", replicates=100)
            self.assertEqual(report["comparisons"][0]["common_items"], 40)

    def test_jobs_with_different_seeds_compare_through_ladder_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = []
            for label, seed, level_50 in (("weak", 3, 4.0), ("strong", 4, 6.0)):
                body = f"""
          seed: {seed}
          families: {{mult: {{levels: [3, 4, 5, 6, 7]}}}}
          items_per_family: 200
          arms: [{{id: arm, temperature: 1.0}}]
"""
                root = Path(tmp) / label
                root.mkdir()
                with FakeServer(FakeModel(level_50=level_50, best_temperature=1.0)) as server:
                    run_dir, _ = run_suite(write_config(root, server.base_url, body))
                jobs.append(load_job(label, find_job_dir(run_dir, None)))
            report = build_report(jobs, baseline="weak:arm", replicates=200)
            self.assertEqual(report["comparisons"][0]["common_items"], 0)
            ladder = report["ladders"]["mult"]
            self.assertAlmostEqual(ladder["weak:arm"]["level_50"], 4.0, delta=0.5)
            self.assertAlmostEqual(ladder["strong:arm"]["level_50"], 6.0, delta=0.5)
            self.assertIn("strong:arm", render_markdown(report))

    def test_configuration_errors_are_reported_before_any_request(self):
        cases = {
            "families: {unknown: {}}\n          arms: [{id: a}]": "unknown family",
            "families: {mult: {}}\n          arms: [{id: a}, {id: a}]": "duplicate arm ids",
            "families: {mult: {}}\n          arms: [{id: a, top_q: 1}]": "unknown field",
            "families: {mult: {levels: [0]}}\n          arms: [{id: a}]": "positive integer",
            "families: {mult: {}}\n          arms: [{id: a}]\n          reference_arm: b": "unknown arm",
            "families: {mult: {}}\n          arms: [{id: a}]\n"
            "          performance: {concurrency: [4, 8]}": "always measured last",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for body, message in cases.items():
                config = load_config(
                    write_config(Path(tmp), "http://127.0.0.1:1/v1", "          " + body)
                )
                with self.assertRaisesRegex(ConfigError, message):
                    validate_suite(config, "s")


if __name__ == "__main__":
    unittest.main()
