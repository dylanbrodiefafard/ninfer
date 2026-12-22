"""CPU contract checks for the helper-check runner."""

import itertools
import unittest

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


if __name__ == "__main__":
    unittest.main()
