"""Compare the layer-bank decode with the artifact's single-plane NumPy decode."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from iq_bank_decode import decode_bank

from tools.artifact.container import Artifact
from tools.artifact.geometry import iq_lane_tiles_geometry
from tools.artifact.ggml_layouts import decode_iq_lane_tiles_plane
from tools.convert.deepseek_v4_1_flash.inventory import HIDDEN, INTERMEDIATE
from tools.convert.deepseek_v4_1_flash.profiles import DECOMP, layer_prefix

WORKERS = min(8, len(os.sched_getaffinity(0)))
FORMATS = ("GGML_IQ1_M", "GGML_IQ2_XXS", "GGML_IQ2_XS", "MXFP4_E2M1")
SHAPES = ((2 * INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE))


def setUpModule():
    # Bound Torch's CPU intra-op pool too. The oracle pool and Torch run in separate phases.
    threads = torch.get_num_threads()
    unittest.addModuleCleanup(torch.set_num_threads, threads)
    torch.set_num_threads(WORKERS)


class BankDecodeTest(unittest.TestCase):
    def check_bank(self, planes, fmt, rows, k):
        actual = decode_bank(torch.from_numpy(planes), fmt, rows, k)
        self.assertEqual(actual.dtype, torch.uint8)
        self.assertEqual(actual.device.type, "cpu")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            expected = list(
                pool.map(lambda plane: decode_iq_lane_tiles_plane(plane, fmt, rows, k), planes)
            )
        np.testing.assert_array_equal(actual.numpy(), np.stack(expected))

    def test_random_planes(self):
        rng = np.random.default_rng(1214)
        for fmt in FORMATS:
            for rows, k in SHAPES:
                with self.subTest(format=fmt, rows=rows, k=k):
                    geo = iq_lane_tiles_geometry(fmt, (3, rows, k))
                    planes = rng.integers(0, 256, (geo.experts, geo.plane_bytes), dtype=np.uint8)
                    self.check_bank(planes, fmt, rows, k)

    def test_real_records(self):
        path = os.environ.get("NINFER_IQ_TEST_ARTIFACT")
        if path is None:
            self.skipTest("set NINFER_IQ_TEST_ARTIFACT to the protected 1214 superset")
        with Artifact.open(path) as artifact:
            # Layers 0 and 23 together cover all four codecs, including the protected overlay.
            for layer in (0, 23):
                pre = layer_prefix(layer)
                for bank in ("routed_experts/", DECOMP.extra_path, DECOMP.extra_path + "native/"):
                    for part in ("gate_up", "down"):
                        obj = artifact.find(pre + bank + part)
                        with self.subTest(object=obj.name, format=obj.format):
                            count, rows, k = obj.shape
                            with artifact.payload(obj) as raw:
                                planes = np.frombuffer(raw, np.uint8).reshape(count, -1)[
                                    [0, count // 2, count - 1]
                                ]
                            self.check_bank(planes, obj.format, rows, k)


if __name__ == "__main__":
    unittest.main()
