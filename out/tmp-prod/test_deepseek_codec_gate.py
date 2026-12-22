"""CPU contract checks for the per-plane codec gate."""

import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import deepseek_balance_gate as balance
import deepseek_codec_gate as codec
import deepseek_main_gate as gate

CONFIG = {
    "image": "sha256:0",
    "argv": ["ninfer-serve", "/models/pack.ninfer", "--port", "8000"],
    "engram": "/ai/engram.ninfer",
    "files": {
        name: {"path": f"/host/{name}", "sha256": "0", "stamp": [1, 2, 3]}
        for name in ("artifact", "engram", "mixed", "receipt")
    },
}


def visit(arm, ms, digests=("a", "b", "c")):
    cells = {cell.name: {"round_forward_ms": ms} for cell in codec.SPEED_CELLS}
    return {
        "arm": arm,
        "placement": {"digests": list(digests), "usable_bytes": [1, 2, 3]},
        "cells": cells,
    }


class CodecGateTest(unittest.TestCase):
    def test_each_part_takes_only_its_own_cards_and_locks(self):
        argv = {part: codec.launch_argv(CONFIG, part) for part in codec.PARTS}
        expected = {
            "primary": (True, False),
            "pairs": (True, False),
            "racecheck": (True, False),
            "program": (True, True),
            "served": (True, True),
            "margin": (True, True),
        }
        for part, (nvidia, amd) in expected.items():
            text = " ".join(argv[part])
            self.assertEqual((gate.GPU in text, "/dev/kfd" in text), (nvidia, amd))
            self.assertEqual([str(lock) in text for lock in gate.LOCKS], [nvidia, amd])
        self.assertEqual(len({value[value.index("--name") + 1] for value in argv.values()}), 6)

    def test_the_plan_pins_every_script_that_the_gate_imports(self):
        here = Path(codec.__file__).resolve().parent
        code = (
            "import sys; from pathlib import Path; import deepseek_codec_gate\n"
            "for m in list(sys.modules.values()):\n"
            "    p = Path(getattr(m, '__file__', None) or '/')\n"
            f"    if p.parent == Path({str(here)!r}): print(p.name)"
        )
        imported = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=here, check=True, capture_output=True, text=True
        )
        self.assertEqual(sorted(imported.stdout.split()), sorted(codec.SCRIPTS))

    def test_seal_takes_a_known_hash_only_for_an_unchanged_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pack = root / "pack"
            pack.write_text("a")
            plan = root / codec.SEALED_BEFORE[-1] / "plan.json"
            plan.parent.mkdir()
            known = {"path": str(pack), "sha256": "known", "stamp": codec.stamp(pack)}
            plan.write_text(json.dumps({"files": {"mixed": known}}))
            with mock.patch.object(codec, "results_root", lambda build: root / build):
                self.assertEqual(codec.known_digest(pack), "known")
                pack.write_text("ab")
                self.assertEqual(codec.known_digest(pack), gate.digest(pack))

    def test_adopt_refuses_any_other_difference(self):
        base = codec.BUILDS["base"].name
        plan = {key: key for key in ("files", "argv", "image", "engram")} | {
            "source_revision": "r",
            "binaries": {"codec": {codec.CUDA_TEST: "sha"}},
        }

        def attempt(part="racecheck", changed="", sha="sha", digests="aa", receipt=None, **own):
            def run(*argv, **_):
                if argv[0] == "git":
                    return changed
                if "sha256sum" in argv:
                    return f"{sha}  test"
                raise AssertionError(argv)

            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                source, target = root / base, root / "own"
                source.mkdir()
                target.mkdir()
                (source / "plan.json").write_text(json.dumps(plan))
                value = {"status": "measured", "result": 1} | (receipt or {})
                (source / "racecheck.json").write_text(json.dumps(value))
                (target / "plan.json").write_text(json.dumps(plan | own))
                with (
                    mock.patch.object(codec, "results_root", lambda build: root / build),
                    mock.patch.object(codec, "ROOT", target),
                    mock.patch.object(gate, "run", run),
                    mock.patch.object(codec, "compare_kernels", mock.Mock(side_effect=digests)),
                ):
                    codec.adopt(part)
                return json.loads((target / "racecheck.json").read_text())

        value = attempt()
        self.assertEqual((value["status"], value["result"]), ("measured", 1))
        self.assertEqual(value["adopted_from"]["build"], base)
        earlier = {"build": "earlier", "receipt_sha256": "x"}
        value = attempt(receipt={"adopted_from": earlier})
        self.assertEqual(value["adopted_from"]["adopted_from"], earlier)
        for case in (
            {"part": "program"},
            {"part": "margin"},
            {"changed": "tests/ops/test_iq_clamped_experts.cpp"},
            {"receipt": {"status": "failed"}},
            {"sha": "other"},
            {"digests": "ab"},
            {"argv": "other"},
        ):
            with self.subTest(case), self.assertRaises(RuntimeError):
                attempt(**case)

    def test_the_container_gives_the_server_what_the_balance_gate_does(self):
        def options(argv):
            flags = ("--device", "-e", "--group-add", "--cap-add", "--ulimit", "--network")
            return {(flag, value) for flag, value in itertools.pairwise(argv) if flag in flags}

        reference = options(balance.launch_argv(CONFIG, ["engine"]))
        for part in ("program", "served", "margin"):
            self.assertEqual(options(codec.launch_argv(CONFIG, part)), reference)

    def test_a_step_replaces_the_containers_environment(self):
        argv = [sys.executable, "-c", "import os; print(os.environ['HIP_VISIBLE_DEVICES'])"]
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(gate, "FDS", ()),
            mock.patch.object(gate, "check_memory"),
            mock.patch.dict(os.environ, HIP_VISIBLE_DEVICES="0,1"),
        ):
            for own, seen in (({}, "0,1"), ({"HIP_VISIBLE_DEVICES": "1"}, "1")):
                console = codec.command(argv, Path(directory), codec.ORACLE, **own)
                self.assertEqual(console.strip(), seen)

    def test_program_judges_the_exact_checks_and_not_the_batching_floors(self):
        exact = {"b1": {"identical": 16, "rows": 16}}
        sound = {
            "eager": exact,
            "verify_eager": exact,
            "expert_profile": "decomp",
            "sampling_mismatches": 0,
            "mixed_inventory": True,
            "ok": False,
        }

        def attempt(code, *extra, **changes):
            def finish(_argv, directory, _limit, passing=(0,)):
                (directory / "report.json").write_text(json.dumps(sound | changes))
                if code not in passing:
                    raise RuntimeError(f"exit code {code}")
                return "console"

            with (
                tempfile.TemporaryDirectory() as folder,
                mock.patch.object(codec, "command", finish),
                mock.patch.object(codec, "placement", lambda console: console),
            ):
                pack = "/mixed.ninfer"
                return codec.program_run(Path(folder), None, CONFIG, "codec", pack, "x", *extra)

        self.assertEqual((attempt(0), attempt(2)), ("console", "console"))
        self.assertEqual(attempt(0, "--resident-only"), "console")
        for code, extra, changes in (
            (1, (), {}),
            (2, ("--resident-only",), {}),
            (2, (), {"sampling_mismatches": 1}),
            (0, (), {"eager": {"b1": {"identical": 15, "rows": 16}}}),
            (0, (), {"mixed_inventory": False}),
        ):
            with self.subTest(code=code, changes=changes), self.assertRaises(RuntimeError):
                attempt(code, *extra, **changes)

    def test_margin_needs_the_option_and_full_helpers(self):
        line = f"deepseek helper margin bytes={128 << 20}\n"
        owners = {
            "usable_bytes": [9, 100 << 20, 90 << 20],
            "durable_and_mirror_bytes": [9, 60 << 20, 80 << 20, 30 << 20, 10 << 20],
        }
        self.assertEqual(codec.require_full_helpers(line, owners), [10 << 20, 0])
        for console in ("", f"deepseek helper margin bytes={512 << 20}\n"):
            with self.assertRaises(RuntimeError):
                codec.require_full_helpers(console, owners)
        owners["durable_and_mirror_bytes"][3] = 0
        with self.assertRaises(RuntimeError):
            codec.require_full_helpers(line, owners)

    def test_service_memory_fails_beyond_the_reserve(self):
        row = (
            "expert-helper service-vram round=decode tokens={} free={} growth-since-upload={} "
            "headroom=33554432\n"
        )
        console = row.format(12, 170_000_000, -4096) + row.format(96, 168_000_000, 2_097_152)
        self.assertEqual(
            codec.service_memory(console),
            {
                "lowest_free_bytes": 168_000_000,
                "largest_growth_bytes": 2_097_152,
                "widest_round_tokens": 96,
            },
        )
        for bad in ("", row.format(96, 1, 33_554_433)):
            with self.assertRaises(RuntimeError):
                codec.service_memory(bad)

    def test_racecheck_steps_check_every_kernel_once(self):
        filters = codec.racecheck_filters()
        self.assertEqual(filters.keys(), codec.STEPS["racecheck"].keys())
        kernels = ("iq_gate_up_decode", "iq_gate_up_wide", "iq_down_decode", "iq_down_wide", "join")

        def checked(options, kernel):
            flags = options[::2]
            hits = [option.removeprefix("kernel_substring=") in kernel for option in options[1::2]]
            self.assertEqual(len(set(flags)), 1)
            return any(hits) if flags[0] == "--kernel-name" else not any(hits)

        for kernel in kernels:
            steps = [
                name for name in filters if checked(filters[name], f"_ZN3ops{kernel}_kernelIE")
            ]
            self.assertEqual(len(steps), 1, kernel)

    def test_uniform_pack_must_keep_its_placement_and_speed(self):
        order = codec.ARM_ORDER
        change = codec.compare([visit(arm, 10.1 if arm == "codec" else 10) for arm in order])
        self.assertAlmostEqual(change["code-c1"]["round_time_change_pct"], 1.0)
        with self.assertRaisesRegex(RuntimeError, "slower than the base"):
            codec.compare([visit(arm, 11 if arm == "codec" else 10) for arm in order])
        moved = [visit(arm, 10, ("x" if arm == "codec" else "a", "b", "c")) for arm in order]
        with self.assertRaisesRegex(RuntimeError, "with equal usable bytes"):
            codec.compare(moved)
        for index, item in enumerate(moved):
            item["placement"]["usable_bytes"] = [index]
        with self.assertRaisesRegex(RuntimeError, "the usable bytes differ too"):
            codec.compare(moved)

    def test_steps_run_once_and_a_failure_keeps_the_others(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good, bad = mock.Mock(return_value=7), mock.Mock(side_effect=RuntimeError("no"))
            for attempt in range(2):
                output = root / f"attempt-{attempt}"
                output.mkdir()
                steps = codec.Steps("program", root, output)
                self.assertIsNone(steps.run("mixed-pinned", bad))
                self.assertIsNone(steps.run("mixed-swapped", good, None))
                self.assertEqual(steps.run("replay", good), 7)
                with self.assertRaisesRegex(
                    RuntimeError, "mixed-pinned: no; mixed-swapped: not run"
                ):
                    steps.finish()
            good.assert_called_once()
            self.assertEqual(bad.call_count, 2)

    def run_command(self, script, stall, cap):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(gate, "check_memory"):
            limit = codec.Limit(0, stall / 60, cap / 60)
            real = codec.limited
            with (
                mock.patch.object(gate, "FDS", ()),
                mock.patch.object(codec, "limited", lambda *a: real(*a, poll_seconds=0.05)),
            ):
                return codec.command([sys.executable, "-uc", script], Path(directory), limit)

    def test_only_silence_or_the_backstop_ends_a_step(self):
        talk = "import time\nfor i in range({}): print(i); time.sleep(0.1)"
        self.assertEqual(len(self.run_command(talk.format(15), 0.7, 30).split()), 15)
        with self.assertRaisesRegex(RuntimeError, "no output"):
            self.run_command("import time; time.sleep(60)", 0.5, 30)
        with self.assertRaisesRegex(RuntimeError, "backstop"):
            self.run_command(talk.format(600), 5, 1)
        with self.assertRaisesRegex(RuntimeError, "exit code 3"):
            self.run_command("raise SystemExit(3)", 5, 30)

    def test_added_codecs_must_be_on_the_required_cards(self):
        line = "deepseek decomp codec {} records=3/30B primary=1 hot={} cold={}\n"
        console = line.format("mxfp4-iq2_xs", 1, 1) + line.format("vq4b6-mxb3", 2, 0)
        with mock.patch.object(codec.balance, "owner_map", return_value={}):
            values = codec.placement(console)
        self.assertEqual(
            codec.added_codec_records(values),
            {"mxfp4": [1, 1, 1], "mxb3": [1, 2, 0], "vq4b6": [1, 2, 0]},
        )
        with self.assertRaisesRegex(RuntimeError, "mxb3"):
            codec.require_added_codecs(values, on_primary=None, on_helpers=True)

    def test_the_server_needs_every_added_codec_on_an_r9700(self):
        codec.require_on_helpers({"mxfp4": [9, 1, 0], "mxb3": [0, 0, 5]})
        with self.assertRaisesRegex(RuntimeError, "no R9700 has mxb3"):
            codec.require_on_helpers({"mxfp4": [9, 1, 1], "mxb3": [5, 0, 0]})
        with self.assertRaisesRegex(RuntimeError, "an R9700 has no added codec"):
            codec.require_on_helpers({"mxfp4": [9, 0, 1], "mxb3": [0, 0, 5]})

    def test_pins_list_the_added_codec_records(self):
        records = {"3": {"new": ["mxb3", "iq1_m"]}, "7": {"new": ["iq1_m", "iq1_m"]}}
        layers = [{"records": records}, {"records": {"5": {"new": ["iq2_xs", "mxfp4"]}}}]
        self.assertEqual(codec.added_codec_pins({"layers": layers}), "0:3\n1:5\n")

    def test_swapped_map_moves_every_primary_record(self):
        layers = [
            {"records": {str(source): {"new": ["vq4b6", "iq2_xs"]} for source in range(60)}}
            for _ in range(4)
        ]
        size = 16 * (5760 * 57 + 2880 * 74) + 4096
        owners = [0 if row % 5 == 0 else 1 + row % 2 for row in range(240)]
        assignment = {"source_ids": list(range(60)) * 4, "owners": owners, "mirrors": [[], []]}
        target = codec.swapped_map(
            assignment, {"layers": layers}, [60 * size, 98 * size, 98 * size]
        )
        moved = target["owners"]
        self.assertTrue(all(new != 0 for old, new in zip(owners, moved, strict=True) if old == 0))
        self.assertLessEqual(max(moved.count(1), moved.count(2)), 98)
        with self.assertRaisesRegex(RuntimeError, "swapped placement needs"):
            codec.swapped_map(assignment, {"layers": layers}, [10 * size, 98 * size, 98 * size])

    def test_copied_map_gives_each_r9700_copies_of_the_other(self):
        plain, added = ["iq2_xs", "iq2_xs"], ["vq4b6", "iq2_xs"]
        layers = [
            {
                "records": {
                    str(source): {"new": plain if source % 10 else added} for source in range(60)
                }
            }
            for _ in range(4)
        ]
        size = 16 * (5760 * 74 + 2880 * 74)
        owners = [row % 3 for row in range(240)]
        swapped = {"source_ids": list(range(60)) * 4, "owners": owners, "mirrors": [[], []]}
        with mock.patch.object(codec, "COPY_BYTES", 20 * size):
            target = codec.copied_map(
                swapped, {"layers": layers}, [130 * size, 82 * size, 82 * size]
            )
            with self.assertRaisesRegex(RuntimeError, "no room for copies"):
                codec.copied_map(swapped, {"layers": layers}, [79 * size] * 3)
        rows = [row for row in range(240) if row % 10 == 0]
        new = target["owners"]
        _, sizes = codec.map_records(target, {"layers": layers})
        for bank, copies in enumerate(target["mirrors"], start=1):
            copied = {row for row, copy in enumerate(copies) if copy}
            self.assertEqual({new[row] for row in copied}, {3 - bank})
            self.assertLessEqual({row for row in rows if new[row] == 3 - bank}, copied)
            self.assertGreaterEqual(len(copied), 20)
            held = copied | {row for row in range(240) if new[row] == bank}
            self.assertLessEqual(sum(sizes[row] for row in held), 82 * size)
        self.assertEqual([new[row] for row in rows], [owners[row] for row in rows])

    def test_judge_placements(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is not installed")
        random = np.random.default_rng(1)
        vocab, rows = 4096, codec.LANES * codec.SOLO_STEPS
        model = random.normal(size=(rows, vocab))
        noise = {name: 0.1 * random.normal(size=model.shape) for name in ("a", "b", "c")}
        # Later rows are not judged, but must be finite.
        later = random.normal(size=(5, vocab))

        def judge(later=later, **changed):
            with tempfile.TemporaryDirectory() as directory:
                paths = {name: Path(directory) / name for name in noise}
                for name, path in paths.items():
                    solo = model + changed.get(name, noise[name])
                    np.concatenate((solo, later)).astype("<f4").tofile(path)
                return codec.judge_placements(paths, vocab)

        sound = judge()
        self.assertEqual((sound["failures"], sound["inspect"]), ([], []))
        # The KL of a small logit error is half its variance.
        self.assertAlmostEqual(sound["pairs"]["a-b"]["kl_mean"], 0.01, delta=0.001)
        self.assertLess(abs(sound["pairs"]["a-b"]["shift"]), 0.01)

        self.assertRegex(judge(c=2 * noise["c"])["failures"][0], "times as far apart as a-b")
        # One lane alone proves no spread.
        one_lane = noise["c"].copy()
        one_lane[: codec.SOLO_STEPS] *= 5
        unproven = judge(c=one_lane)
        self.assertEqual(unproven["failures"], [])
        self.assertIn("not proven", unproven["inspect"][-1])

        shifted = judge(c=noise["c"] + 0.05 * random.normal(size=vocab))
        self.assertEqual(
            shifted["failures"], [f"{pair}: the lanes share a shift" for pair in ("a-c", "b-c")]
        )
        far = judge(**{name: 2 * value for name, value in noise.items()})
        self.assertEqual((far["failures"], len(far["inspect"])), ([], 3))
        self.assertEqual(judge(**dict.fromkeys(noise, 0))["failures"], [])
        for bad in ({"later": later * np.nan}, {"b": noise["b"] + np.inf}):
            with self.assertRaisesRegex(RuntimeError, "not finite"):
                judge(**bad)

    def test_timed_run_mark_covers_only_the_served_part(self):
        with tempfile.TemporaryDirectory() as directory:
            mark = Path(directory) / "TIMED-RUN"
            with mock.patch.object(codec, "TIMED_RUN", mark):
                with codec.timed_run("program"):
                    self.assertFalse(mark.exists())
                with self.assertRaises(RuntimeError), codec.timed_run("served"):
                    self.assertTrue(mark.exists())
                    raise RuntimeError
                self.assertFalse(mark.exists())
                ended = subprocess.Popen(["true"])
                ended.wait()
                mark.write_text(f"deepseek_codec_gate.py {ended.pid}")
                with codec.timed_run("served"):
                    self.assertEqual(mark.read_text().split()[1], str(os.getpid()))
                self.assertFalse(mark.exists())
                mark.write_text("another run")
                with (
                    mock.patch.object(codec.time, "sleep", side_effect=InterruptedError),
                    self.assertRaises(InterruptedError),
                    codec.timed_run("served"),
                ):
                    pass
                self.assertEqual(mark.read_text(), "another run")

    def test_a_stopped_run_stops_its_container_and_removes_the_mark(self):
        script = """
import sys
from pathlib import Path
import deepseek_codec_gate as codec
root = Path(sys.argv[1])
codec.ROOT, codec.TIMED_RUN = root, root / "TIMED-RUN"
codec.gate.check_production = codec.gate.check_memory = lambda: None
codec.locks_free = lambda part: True
codec.require_helper_check = lambda config: None
codec.launch_argv = lambda config, part: ["docker", "run"]
sys.argv = ["gate", "--execute", "--only", "served"]
codec.main()
"""
        docker = (
            '#!/bin/sh\necho "$1" >> "$MARKS/calls"\nif [ "$1" = run ]; then exec sleep 60; fi\n'
        )
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "plan.json").write_text("{}")
                (root / "docker").write_text(docker)
                (root / "docker").chmod(0o755)
                env = os.environ | {
                    "PATH": f"{root}:{os.environ['PATH']}",
                    "MARKS": directory,
                    "PYTHONPATH": str(Path(codec.__file__).parent),
                }
                child = subprocess.Popen([sys.executable, "-Bc", script, directory], env=env)
                limit = time.monotonic() + 30
                while not (root / "calls").exists() and time.monotonic() < limit:
                    time.sleep(0.05)
                self.assertTrue((root / "TIMED-RUN").exists())
                child.send_signal(signum)
                self.assertEqual(child.wait(timeout=30), 128 + signum)
                self.assertFalse((root / "TIMED-RUN").exists())
                self.assertEqual((root / "calls").read_text().split(), ["run", "stop"])

    def test_op_report_needs_passing_cases(self):
        self.assertEqual(codec.op_cases("  PASS x\n24 cases, 0 failed\n"), 24)
        for text in ("24 cases, 1 failed\n", "0 cases, 0 failed\n", "SKIP\n"):
            with self.assertRaises(RuntimeError):
                codec.op_cases(text)

    def test_the_r9700_parts_need_the_helper_check_of_the_same_build(self):
        built = {gate.SERVER: "s", codec.HIP_TEST: "a"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "plan.json").write_text(json.dumps({"binaries": {"codec": built}}))
            started = mock.Mock(side_effect=InterruptedError)
            with (
                mock.patch.object(codec, "HELPER_CHECK", root / "check"),
                mock.patch.object(codec, "ROOT", root),
                mock.patch.object(gate, "check_production", started),
            ):
                (root / "check").mkdir()
                for passed in codec.HELPER_CHECK_PARTS:
                    receipt = root / f"check/{passed}.json"
                    for part in ("program", "served", "margin"):
                        with self.assertRaisesRegex(RuntimeError, f"{passed} first"):
                            codec.execute(part)
                    receipt.write_text(json.dumps({"binaries": built | {gate.SERVER: "other"}}))
                    with self.assertRaisesRegex(RuntimeError, "another build"):
                        codec.execute("program")
                    receipt.write_text(json.dumps({"binaries": built}))
                started.assert_not_called()
                with self.assertRaises(InterruptedError):
                    codec.execute("program")
                (root / "check/op.json").unlink()
                with self.assertRaises(InterruptedError):
                    codec.execute("primary")

    def test_a_changed_pack_stops_the_pair_part(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pack"
            path.write_bytes(b"1")
            before = codec.stamp(path)
            self.assertEqual(json.loads(json.dumps(before)), codec.stamp(path))
            path.write_bytes(b"22")
            self.assertNotEqual(before, codec.stamp(path))


if __name__ == "__main__":
    unittest.main()
