"""CPU contract checks for the helper-check runner."""

import contextlib
import io
import itertools
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import deepseek_balance_gate as balance
import deepseek_helper_check as check
from test_deepseek_codec_gate import CONFIG

VISITS = 8


def options(argv):
    flags = ("--device", "-e", "--group-add", "--cap-add", "--ulimit", "--network")
    return {(flag, value) for flag, value in itertools.pairwise(argv) if flag in flags}


class HelperCheckTest(unittest.TestCase):
    def test_the_all_card_parts_get_what_the_balance_gate_gives_its_server(self):
        reference = options(balance.launch_argv(CONFIG, ["engine"]))
        for part in (*check.MODES, "speed"):
            with self.subTest(part):
                self.assertEqual(options(check.launch_argv(CONFIG, part, VISITS)), reference)

    def test_the_5090_parts_get_no_r9700(self):
        for part in check.PRIMARY_ONLY:
            with self.subTest(part):
                given = " ".join(check.launch_argv(CONFIG, part, VISITS))
                for word in ("/dev/kfd", "/dev/dri", "/locks/1", "HIP_VISIBLE_DEVICES"):
                    self.assertNotIn(word, given)

    def test_the_kernel_part_gets_both_r9700s_and_nothing_of_the_5090(self):
        argv = check.launch_argv(CONFIG, "kernels", VISITS)
        reference = options(balance.launch_argv(CONFIG, ["engine"]))
        given = options(argv)
        self.assertLessEqual(given, reference)
        for _, value in reference - given:
            self.assertRegex(value, "^(nvidia.com/gpu|CUDA_VISIBLE_DEVICES)=")
        self.assertNotIn("/locks/0", " ".join(argv))

    def test_only_this_builds_programs_get_the_rocr_setting(self):
        codec = check.codec
        environment = {"HOME": "/", "HSA_USE_SVM": "1"}
        on, off = {"HOME": "/", **codec.ROCR_VARIABLES}, {"HOME": "/"}
        ours, copy = check.BUILD / check.PARITY, f"{check.gate.VERIFIED}/codec-ninfer-serve"
        for argv, expected in (
            (["stdbuf", ours, "--x"], on),
            (["nice", copy], on),
            ([check.AHEAD_BASE / check.PARITY], off),
            ([check.BASE / check.gate.SERVER], off),
            ([f"{check.gate.VERIFIED}/base-ninfer-serve"], off),
        ):
            with mock.patch.object(codec, "ROCR_DRIVER_MEMORY", True):
                self.assertEqual(codec.rocr_environment(argv, environment), expected)
                self.assertEqual(codec.rocr_environment(argv, environment, False), off)
            with mock.patch.object(codec, "ROCR_DRIVER_MEMORY", False):
                self.assertEqual(codec.rocr_environment(argv, environment), off)
                self.assertEqual(codec.rocr_environment(argv, environment, True), on)

    def test_a_pass_names_the_setting_it_holds_for(self):
        setting = check.codec.ROCR_DRIVER_MEMORY
        for part in check.PARTS:
            independent = part in (*check.PRIMARY_ONLY, *check.HELPERS_ONLY, "mailbox-speed")
            self.assertEqual(check.rocr_setting(part), None if independent else setting)

    def test_the_mailbox_part_runs_every_case_on_both_cards(self):
        source = Path(check.__file__).resolve().parents[2] / "tests/CMakeLists.txt"
        cases = set(re.findall(r"ninfer_expert_mailbox_test> ([\w-]+)\)", source.read_text()))
        # The whole suite, which runs without an argument, contains these.
        inside = {"prefill-cancel", "host-exception-reuse", "split", "host-abort", "iq-geometry"}
        self.assertEqual(set(check.MAILBOX_TESTS) - {"suite"}, cases - inside)
        ran = []
        with mock.patch.object(check, "run_step", lambda *a, **env: ran.append((a[2], a[4], env))):
            check.mailbox(None, None, None, None)
        self.assertEqual(len(ran), 2 * len(check.MAILBOX_TESTS))
        self.assertEqual(len({name for name, _, _ in ran}), len(ran))
        cards = {env["NINFER_EXPERT_MAILBOX_HELPER_PCI"] for _, _, env in ran}
        self.assertEqual(cards, set(check.gate.HELPERS))

    def test_the_speed_comparison_starts_the_right_server_and_finds_a_loss(self):
        started = []

        @contextlib.contextmanager
        def server(step, _limit, binary, _config, rocr):
            started.append((Path(binary).name, rocr))
            (step / "console.log").write_text(
                "deepseek expert owner layer=0 primary=1/1B hot=1/1B cold=1/1B\n"
            )
            yield None, 0, {"digests": ["a"], "usable_bytes": [1]}, 0.0

        def cell(*_):
            # The server with driver memory is 10% slower, with 0.1% of noise.
            slow = 1.1 if started[-1][1] else 1.0
            return 0, {"round_forward_ms": slow * (20 + 0.02 * (len(started) % 2))}

        long = {"prefill_tok_s": 6000.0, "mixed_decode_tok_s": 100.0}
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(check.codec, "server", server),
            mock.patch.object(check.gate, "measure_cell", cell),
            mock.patch.object(check.balance, "long_cell", lambda *_: long),
        ):
            visits = [
                check.mailbox_visit(Path(directory) / f"{i}-{arm}", None, None, arm)
                for i, arm in enumerate(check.MAILBOX_ORDER)
            ]
        old, new = (f"{path.name}-ninfer-serve" for path in (check.MAILBOX_BASE, check.BUILD))
        arms = [(old, False), (new, False), (new, True)]
        self.assertEqual(started, (arms + arms[::-1]) * 2)
        changes = check.mailbox_changes(visits)
        self.assertEqual(len(changes), 3 * 5)
        mean, low, high = changes["mailbox+rocr against mailbox, code-c8"]
        self.assertTrue(-9.5 < mean < -8.7 and low < mean < high < 0, changes)
        self.assertEqual(changes["mailbox+rocr against before, prefill"], [0.0, 0.0, 0.0])
        _, low, high = changes["mailbox against before, code-c1"]
        self.assertTrue(low <= 0 <= high)

    def test_the_speed_comparison_names_the_moved_records_and_goes_on(self):
        def visit(_step, _limit, _config, arm):
            other = arm == "mailbox+rocr"
            return {
                "arm": arm,
                "placement": {
                    "digests": ["b" if other else "a", "h", "c"],
                    "usable_bytes": [100 << 20, (90 if other else 100) << 20, 100 << 20],
                },
                "records": [[43, 85, 167], [40, 87, 163]]
                if other
                else [[43, 88, 164], [37, 87, 166]],
                "rates": {"decode": 50.0},
            }

        written, printed = {}, io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(check, "mailbox_visit", visit),
            mock.patch.object(check.gate, "VERIFIED", Path(directory)),
            mock.patch.object(check.gate, "digest", lambda _: check.MAILBOX_BASE_SHA256),
            mock.patch.object(Path, "read_bytes", lambda _: b""),
            mock.patch.object(check.codec, "atomic_json", lambda _, value: written.update(value)),
            contextlib.redirect_stdout(printed),
        ):
            check.mailbox_speed(Path(directory), None, None, None)
        self.assertEqual(list(written["other_placement"]), ["mailbox+rocr"])
        self.assertEqual(len(written["rates_pct"]), 3)
        text = written["other_placement"]["mailbox+rocr"]
        for line in (
            "at least 6 records have another owner, in 2 layers",
            "5090: +3 records, now 83; usable memory +0.0 MiB",
            "hot R9700: -3 records, now 172; usable memory -10.0 MiB",
            "cold R9700: +0 records, now 330; usable memory +0.0 MiB",
            "different maps: owners",
        ):
            self.assertIn(line, text)
        self.assertEqual(printed.getvalue().count("OTHER EXPERT PLACEMENT"), 1)

    def test_one_server_must_place_the_experts_alike_at_every_start(self):
        digests = iter("abcdefghijkl")

        def visit(_step, _limit, _config, arm):
            placement = {"digests": [next(digests)] * 3, "usable_bytes": [1, 1, 1]}
            return {"arm": arm, "placement": placement, "records": [[1, 1, 1]]}

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(check, "mailbox_visit", visit),
            mock.patch.object(check.gate, "VERIFIED", Path(directory)),
            mock.patch.object(check.gate, "digest", lambda _: check.MAILBOX_BASE_SHA256),
            mock.patch.object(Path, "read_bytes", lambda _: b""),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "place the production pack differently"),
        ):
            check.mailbox_speed(Path(directory), None, None, None)

    def test_the_owners_come_from_the_start_report(self):
        report = "".join(
            f"deepseek expert owner layer={layer} primary=4{layer}/9B hot=8/7B cold=16/5B\n"
            for layer in range(3)
        )
        self.assertEqual(check.owned_records(report), [[40, 8, 16], [41, 8, 16], [42, 8, 16]])
        with self.assertRaises(RuntimeError):
            check.owned_records(report.split("\n", 1)[1])


if __name__ == "__main__":
    unittest.main()
