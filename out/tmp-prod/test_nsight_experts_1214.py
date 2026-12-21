"""CPU tests for offline expert attribution using a synthetic Nsight export."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from nsight_capture_1214 import ACCEPT, COMMIT, JOIN
from nsight_experts_1214 import analyze


class Trace:
    def __init__(self, db):
        self.db = db
        db.executescript(
            """
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                start, end, correlationId, shortName, gridX, gridY, demangledName, deviceId, globalPid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, correlationId, nameId, globalTid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, correlationId, copyKind, bytes,
                                                    deviceId, globalPid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start, end, deviceId, globalPid);
            """
        )
        self.strings = {}

    def text(self, value):
        if value not in self.strings:
            self.strings[value] = self.db.execute(
                "INSERT INTO StringIds(value) VALUES(?)", (value,)
            ).lastrowid
        return self.strings[value]

    def kernel(self, start, end, corr, name, *, x=1, y=1, templates=""):
        signature = f"void ninfer::{name}<{templates}>(Params)" if templates else name
        self.db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?,?,?,?)",
            (start, end, corr, self.text(name), x, y, self.text(signature), 0, 1 << 24),
        )

    def api(self, start, end, corr, name):
        self.db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,?,?,?)",
            (start, end, corr, self.text(name), (1 << 24) + 2),
        )

    def copy(self, start, end, corr, kind, size):
        self.db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(?,?,?,?,?,?,?)",
            (start, end, corr, kind, size, 0, 1 << 24),
        )

    def graph(self, launch, corr, width):
        self.api(launch, launch + 1, corr, "cudaGraphLaunch_v10000")
        for layer in range(40):
            t = launch + 20 + 20 * layer
            self.kernel(t, t + 2, corr, "pair_mailbox_publish")
            self.kernel(t + 14, t + 19, corr, JOIN, x=width)
        if width > 1:
            self.kernel(launch + 840, launch + 841, corr, ACCEPT, y=width)

    def k0(self, launch, corr, end, *, complete=True):
        self.graph(launch, corr, 1)
        for i in range(3):
            self.kernel(launch + 840 + i, launch + 841 + i, corr, COMMIT)
        self.api(end - 30, end - 29, corr + 1, "cudaMemcpyAsync_v3020")
        self.copy(end - 25, end - 21, corr + 1, 2, 4)
        if complete:
            self.api(end - 24, end, corr + 2, "cudaStreamSynchronize_v3020")

    def draft(self, *, missing_merge):
        corr = 2
        self.api(1001, 1002, corr, "cudaGraphLaunch_v10000")
        geometry = "MoeGroupingGeometry<(int)64, (int)3, (bool)0, (bool)0>"
        for i in range(3):
            t = 1010 + 20 * i
            self.kernel(
                t,
                t + 4,
                corr,
                "iq_gate_up_decode_kernel",
                templates=f"{geometry}, IqLaneMxfp4, (int)8",
            )
            self.kernel(
                t + 4, t + 8, corr, "iq_down_decode_kernel", templates="IqLaneMxfp4, (int)8"
            )
            if not (missing_merge and i == 2):
                self.kernel(t + 8, t + 9, corr, "moe_merge_kernel", y=5, templates=geometry)
        self.kernel(1078, 1086, corr, "dspark_draft_merge_kernel")

    def verify(self):
        corr = 3
        self.graph(1100, corr, 6)
        self.kernel(
            1123, 1130, corr, "iq_gate_up_decode_kernel", y=36, templates="IqLaneMxfp4, (int)8"
        )
        self.kernel(
            1127, 1136, corr, "iq_down_decode_kernel", y=36, templates="IqLaneMxfp4, (int)8"
        )
        self.copy(1121, 1125, corr, 1, 24)
        self.db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES(1128,1132,0,?)", (1 << 24,))
        self.kernel(1142, 1144, corr, "iq_gate_up_wide_kernel", templates="IqLaneIq1M")
        self.kernel(1144, 1151, corr, "iq_down_wide_kernel", templates="IqLaneIq2Xxs")
        self.kernel(1162, 1172, corr, "iq_down_decode_kernel", templates="IqLaneIq2Xs, (int)8")
        for i in range(15):
            t = 1182 + 20 * i
            self.kernel(t, t + 12, corr, f"attention_{i:02}")
        for i in range(3):
            t = 1950 + 5 * i
            self.api(t, t + 1, 4 + i, "cudaLaunchKernel_v7000")
            self.kernel(t + 1, t + 3, 4 + i, COMMIT)
        self.api(1970, 2000, 7, "cudaStreamSynchronize_v3020")


def make_capture(path, *, missing_merge=False, build=False):
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db, db:
        trace = Trace(db)
        trace.k0(1, 20, 1000)
        trace.draft(missing_merge=missing_merge)
        if build:
            trace.api(1088, 1095, 9, "cudaGraphInstantiate_v12000")
        trace.verify()
        trace.k0(2100, 30, 3000)
        trace.k0(3100, 40, 4000, complete=False)


def experts(round_report):
    return {
        (r["role"], r["codec"], r["projection"], r["shape"]): r for r in round_report["experts"]
    }


class ExpertAnalysisTest(unittest.TestCase):
    def test_cli_settled_rounds_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c1" / "capture.sqlite"
            make_capture(path)
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("nsight_experts_1214.py")),
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        (cell,) = json.loads(result.stdout)["cells"]
        self.assertEqual((cell["cell"], cell["concurrency"], cell["settled_rounds"]), ("c1", 1, 2))
        verify, k0 = cell["rounds"]
        self.assertEqual(
            (verify["start_ns"], verify["end_ns"], verify["verify_width"]), (1000, 2000, 6)
        )
        self.assertEqual((k0["start_ns"], k0["end_ns"], k0["verify_width"]), (2000, 3000, 1))
        self.assertEqual(k0["experts"], [])
        self.assertEqual(
            [
                (g["draft_length"], g["replayed_rounds"], g["graph_build_rounds"])
                for g in cell["draft_lengths"]
            ],
            [(0, 1, 0), (5, 1, 0)],
        )
        self.assertEqual(cell["draft_lengths"][1]["experts"], verify["experts"])
        self.assertEqual(cell["draft_lengths"][1]["median_round_ns"], 1000)
        self.assertEqual(verify["helper_join_ns"], 200)
        rows = experts(verify)
        gate = rows["target", "MXFP4", "gate_up", "compact"]
        down = rows["target", "MXFP4", "down", "compact"]
        self.assertEqual((gate["gpu_ns"], gate["launches"], gate["sole_cuda_ns"]), (7, 1, 2))
        self.assertEqual(
            (down["gpu_ns"], down["overlaps_helper_join_ns"], down["sole_cuda_ns"]), (9, 2, 2)
        )
        self.assertEqual(down["between_publish_and_join_ns"], 7)
        self.assertAlmostEqual(down["round_share_pct"], 0.9)
        self.assertIsNone(down["ns_per_routed_token"])
        for codec, stage, shape in [
            ("IQ1_M", "gate_up", "wide"),
            ("IQ2_XXS", "down", "wide"),
            ("IQ2_XS", "down", "compact"),
        ]:
            self.assertEqual(rows["target", codec, stage, shape]["launches"], 1)
        draft = rows["dspark", "MXFP4", "gate_up", "compact"]
        self.assertEqual((draft["gpu_ns"], draft["launches"], draft["routed_tokens"]), (12, 3, 45))
        self.assertAlmostEqual(draft["ns_per_routed_token"], 12 / 45)
        self.assertAlmostEqual(
            experts(cell)["target", "MXFP4", "down", "compact"]["round_share_pct"], 0.45
        )
        ranked = verify["top_15_critical_path_proxy"]
        self.assertEqual(len(ranked), 15)
        self.assertEqual((ranked[0]["kernel"], ranked[0]["sole_cuda_ns"]), (JOIN, 198))
        self.assertEqual(ranked[1]["kernel"], "pair_mailbox_publish")
        self.assertIn(("attention_00", 12), [(r["kernel"], r["sole_cuda_ns"]) for r in ranked])
        self.assertEqual(cell["top_15_critical_path_proxy"][0]["sole_cuda_ns"], 398)

    def test_graph_building_round_is_counted_but_not_measured_per_draft_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c1" / "capture.sqlite"
            make_capture(path, build=True)
            report = analyze(path, 1)
        k5 = report["draft_lengths"][1]
        self.assertEqual((k5["rounds"], k5["graph_build_rounds"]), (1, 1))
        self.assertIsNone(k5["median_round_ns"])
        self.assertEqual(k5["experts"], [])
        self.assertTrue(report["experts"])

    def test_draft_without_complete_merge_geometry_has_no_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c1" / "capture.sqlite"
            make_capture(path, missing_merge=True)
            report = analyze(path, 1)
        draft = experts(report)["dspark", "MXFP4", "down", "compact"]
        self.assertEqual(draft["launches"], 3)
        self.assertIsNone(draft["routed_tokens"])


if __name__ == "__main__":
    unittest.main()
