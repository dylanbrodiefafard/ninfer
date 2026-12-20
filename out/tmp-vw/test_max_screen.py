"""Verify the damage screen's BOS readback from its host residual spool."""

import unittest
from contextlib import ExitStack

import numpy as np
import torch
from max_screen import base, spooled_bos


class ScreenBosTest(unittest.TestCase):
    def test_spooled_bos_preserves_rows_and_bits(self):
        device = torch.device("cpu")
        hc, dim = base.ref.HC, base.ref.DIM
        # Include signed zero, a subnormal, and a negative finite value.
        words = torch.tensor([-32768, 0, 1, -16256, 16384], dtype=torch.int16)
        residual = words.view(torch.bfloat16)[:, None, None].expand(-1, hc, dim)
        offsets = [0, 2, 3]
        with ExitStack() as stack:
            ring = base.SpoolRing(stack, device, base.Timing(device))
            state = base.Spool(stack, None, "promoted", ring, len(words))
            state.write("residual", 0, residual[:3])
            state.write("residual", 3, residual[3:])
            ring.settle()
            snapshot = spooled_bos(state, offsets)
            # The next layer overwrites the spool, not the saved BOS result.
            state.write("residual", 0, torch.zeros_like(residual))
            ring.settle()
        expected = np.broadcast_to(
            (words.numpy().view(np.uint16)[offsets].astype(np.uint32) << 16)[:, None],
            (len(offsets), hc * dim),
        )
        self.assertEqual(snapshot.dtype, np.float32)
        np.testing.assert_array_equal(snapshot.view(np.uint32), expected)


if __name__ == "__main__":
    unittest.main()
