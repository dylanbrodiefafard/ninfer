"""CPU checks for the mixed-codec qualification runners, without launching GPU work."""

import json
import os
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import max_gpu


class LegacyParityTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_live_fallback_restarts_both_builds_at_the_same_kv(self):
        log = self.root / "visits"
        binary = "src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_dspark"
        for arm in ("base", "reviewed"):
            path = self.root / arm / binary
            path.parent.mkdir(parents=True)
            path.write_text(
                "#!/usr/bin/env python3.11\n"
                "import os, sys, json\n"
                "from pathlib import Path\n"
                f"arm = {arm!r}\n"
                "argv = sys.argv\n"
                "def arg(flag):\n"
                "    return argv[argv.index(flag) + 1]\n"
                "kv = arg('--kv-capacity')\n"
                "with Path(os.environ['VISITS']).open('a') as log:\n"
                "    print(arm, kv, arg('--expert-profile'), arg('--prefill-mode'), file=log)\n"
                "if arm == 'reviewed' and kv == '2970000':\n"
                "    print('ninfer_deepseek_v4_1_flash_dspark: '\n"
                "          'DSpark verification did not dispatch a stocked copy', file=sys.stderr)\n"
                "    sys.exit(1)\n"
                "Path(arg('--out')).write_text(json.dumps({'ok': True, 'ranked_mirror_parity': "
                "{'verify': {'copy_routes': 1}}}))\n"
                "Path(arg('--ranked-mirror-parity')).write_bytes(b'logits')\n"
            )
            path.chmod(0o755)
        result = subprocess.run(
            [
                "bash",
                str(Path(__file__).with_name("live_legacy_parity.sh")),
                str(self.root / "base"),
                str(self.root / "reviewed"),
                "weights",
                "cal1",
                "replay",
                "engram",
                str(self.root / "output"),
                "prompt",
            ],
            env=os.environ
            | {
                "HOT_PCI": "hot",
                "COLD_PCI": "cold",
                "LIVE_KV": "2970000",
                "AUDIT_KV": "2000000",
                "VISITS": str(log),
            },
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            log.read_text().splitlines(),
            [
                "base 2970000 cal1 replay",
                "reviewed 2970000 cal1 replay",
                "base 2000000 cal1 replay",
                "reviewed 2000000 cal1 replay",
            ],
        )
        self.assertEqual((self.root / "output/passed-kv").read_text(), "2000000\n")

    def test_served_identity_launches_and_records_explicit_cal1(self):
        prod, cal1 = self.root / "prod.ninfer", self.root / "cal1.ninfer"
        prod.touch()
        cal1.touch()
        base, reviewed = self.root / "base", self.root / "reviewed"
        for build in (base, reviewed):
            (build / "apps").mkdir(parents=True)
            (build / "apps/ninfer-serve").touch()
        commands = []

        def debugger(command, tag):
            commands.append(command)
            maps = [self.root / f"{tag}.{i}" for i in range(3)]
            for path, size in zip(maps, (7680, 960, 960), strict=True):
                path.write_bytes(b"1" * size)
            return command, None, maps

        @contextmanager
        def serve(command, tag, *, debugger_pid):
            self.assertIsNone(debugger_pid)
            log = self.root / f"{tag}.server.log"
            log.write_text("deepseek expert owner map=served-ranked-mirrors \n")
            records = [
                dict(type="request", id=5, prompt_tokens=3, output_tokens=2),
                dict(type="request", id=6, prompt_tokens=4, output_tokens=2),
                dict(type="round", id=5, k=4, extent=8),
                dict(type="round", id=6, k=4, extent=8),
            ]
            Path(command[command.index("--speculation-log") + 1]).write_text(
                "\n".join(map(json.dumps, records))
            )
            yield log

        with (
            patch.multiple(max_gpu, PROD=prod, debugger=debugger, serve=serve),
            patch.multiple(max_gpu.gpu, BUILD=reviewed, INCUMBENT=base, WORK=self.root),
            patch.multiple(
                max_gpu.served,
                vocabulary=lambda _: [],
                ids_by_bytes=lambda _: {},
                collect=lambda *_: [
                    dict(prompt_tokens=3, completion_tokens=2),
                    dict(prompt_tokens=4, completion_tokens=2),
                ],
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "explicit cal1 needs a profiled superset"):
                max_gpu.identity("engram", 100, 200, cal1_weights=prod, modes=("full",))
            max_gpu.identity("engram", 100, 200, cal1_weights=cal1, modes=("full",))
        incumbent, candidate = commands
        self.assertEqual(incumbent[1], prod)
        self.assertNotIn("--expert-profile", incumbent)
        self.assertEqual(candidate[:2], [reviewed / "apps/ninfer-serve", cal1])
        self.assertEqual(candidate[-2:], ["--expert-profile", "cal1"])
        self.assertEqual(
            json.loads((self.root / "full-cal1.identity.json").read_bytes()),
            dict(
                artifact=str(cal1),
                executable=str(reviewed / "apps/ninfer-serve"),
                profile="cal1",
                prefill_mode="full",
                kv_capacity=200,
                live_verify_request_ids=[5, 6],
            ),
        )


if __name__ == "__main__":
    unittest.main()
