"""DeepSeek-V4.1-Flash reference oracles: codecs, state codecs, Engram hash and tokenizer fixtures.

The codec decoders are checked bit-exactly against gguf-py's independent numpy dequantizers and
against hand-computed blocks; the state codecs against ml_dtypes' FP8/FP4 rounding; the Engram
constants against the GGUF metadata and the hash against a scalar transcription of llama.cpp's
u64 formulation. Tests that need the local GGUF (`NINFER_DS41_GGUF_DIR`, default the maintainer's
download) or an optional package skip when it is absent.
"""

import importlib.util
import json
import os
import struct
import unittest
from pathlib import Path

import numpy as np

from tools.reference.deepseek_v4_1_flash import codecs, engram, state_codecs

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests/fixtures/deepseek_v4_1_flash"
GGUF_DIR = Path(
    os.environ.get(
        "NINFER_DS41_GGUF_DIR",
        "/mnt/mediapool/jared_things/local_llm/models/deepseek-v4.1-flash-1017-gguf",
    )
)
HAVE_GGUF_FILES = (GGUF_DIR / "IQ2_XXS").is_dir()
HAVE_GGUF_PY = importlib.util.find_spec("gguf") is not None
HAVE_ML_DTYPES = importlib.util.find_spec("ml_dtypes") is not None
HAVE_REGEX = importlib.util.find_spec("regex") is not None


def _model():
    from tools.reference.deepseek_v4_1_flash.gguf_read import GGUFModel, coder_shards

    return GGUFModel(coder_shards(GGUF_DIR))


def _random_blocks(codec, n, rng):
    """Random block bytes with finite FP16 scales (NaN/Inf scales are a converter error)."""
    nbytes, _ = codecs.BLOCK[codec]
    raw = rng.integers(0, 256, (n, nbytes), dtype=np.uint8)
    scale_bits = (
        (rng.standard_normal(n) * 0.02).astype(np.float16).view(np.uint16).astype(np.uint32)
    )
    if codec == "IQ1_M":
        words = raw[:, 48:56].copy().view("<u2").astype(np.uint32)
        for i in range(4):
            words[:, i] = (words[:, i] & 0x0FFF) | (((scale_bits >> (4 * i)) & 15) << 12)
        raw[:, 48:56] = words.astype("<u2").view(np.uint8).reshape(n, 8)
    else:
        raw[:, 0:2] = scale_bits.astype("<u2").view(np.uint8).reshape(n, 2)
        if codec == "Q5_K":
            dmin = (rng.standard_normal(n) * 0.02).astype(np.float16)
            raw[:, 2:4] = dmin.view(np.uint8).reshape(n, 2)
    return raw


def _same_bits(a, b):
    return np.array_equal(
        np.asarray(a, np.float32).view(np.uint32), np.asarray(b, np.float32).view(np.uint32)
    )


def _f16(value):
    return struct.pack("<e", value)


class CodecSpotDecodes(unittest.TestCase):
    """Hand-computed values of single blocks, from the format description alone."""

    def test_iq2_xxs(self):
        # Sub-block 0: grid indices (0, 1, 2, 3), sign indices (1, 0, 0, 0), ls = 3; d = 0.5.
        # db = 0.5 * 3.5 * 0.25 = 0.4375. grid[0] = 8 x8; grid[1] = 0x080808080808082b, whose
        # little-endian byte 0 (weight 0) is 43; ksigns[1] = 0x81 negates weights 0 and 7 of group 0.
        aux1 = 1 | (3 << 28)
        sub0 = bytes([0, 1, 2, 3]) + struct.pack("<I", aux1)
        block = _f16(0.5) + sub0 + bytes(56)
        w = codecs.decode_iq2_xxs(np.frombuffer(block, np.uint8))
        db = 0.4375
        np.testing.assert_array_equal(w[0:8], np.float32([-8 * db] + [8 * db] * 6 + [-8 * db]))
        np.testing.assert_array_equal(w[8:16], np.float32([43 * db] + [8 * db] * 7))
        # Sub-blocks 1..7 have ls = 0 (db = 0.0625), index 0 and sign index 0: all +8 * 0.0625.
        np.testing.assert_array_equal(w[32:], np.float32(0.5))

    def test_iq2_xs(self):
        # qs[0] = grid 1 (weight 0 is 43) with sign index 2 (ksigns[2] = 0x82: weights 1 and 7
        # negative); scales[0]
        # low nibble 5 -> d * 5.5 * 0.25 for qs[0..1], high nibble 0 for qs[2..3]; d = 1.
        qs = [1 | (2 << 9)] + [0] * 31
        block = _f16(1.0) + struct.pack("<32H", *qs) + bytes([0x05] + [0] * 7)
        w = codecs.decode_iq2_xs(np.frombuffer(block, np.uint8))
        s = 5.5 * 0.25
        np.testing.assert_array_equal(
            w[0:8], np.float32([43 * s, -8 * s, 8 * s, 8 * s, 8 * s, 8 * s, 8 * s, -8 * s])
        )
        np.testing.assert_array_equal(w[8:16], np.float32(8 * s))
        np.testing.assert_array_equal(w[16:32], np.float32(8 * 0.125))

    def test_iq1_m(self):
        # d = 2.0 = 0x4000 scattered: nibble 3 (0x4) into the top nibble of scales word 3.
        # Word 0 holds s1 = 1 (bits 0-2) and s2 = 2 (bits 3-5) of block 0: multipliers 3 and 5.
        # Group 0 of block 0 uses grid index 0 (all -1) with qh[0] low nibble 0 (delta +0.125);
        # group 1 uses index 0 with the high nibble 8 (delta -0.125).
        words = [1 | (2 << 3), 0, 0, 0x4000]
        qh = [0x80] + [0] * 15
        block = bytes(32) + bytes(qh) + struct.pack("<4H", *words)
        w = codecs.decode_iq1_m(np.frombuffer(block, np.uint8))
        self.assertEqual(float(codecs.iq1m_scale(np.frombuffer(block, np.uint8))[0]), 2.0)
        np.testing.assert_array_equal(w[0:8], np.float32(2.0 * 3 * (-1 + 0.125)))
        np.testing.assert_array_equal(w[8:16], np.float32(2.0 * 3 * (-1 - 0.125)))
        np.testing.assert_array_equal(w[16:32], np.float32(2.0 * 5 * (-1 + 0.125)))

    def test_iq4_nl(self):
        block = _f16(0.25) + bytes([0x0F | (0x0 << 4), 0x87] + [0x88] * 14)
        w = codecs.decode_iq4_nl(np.frombuffer(block, np.uint8))
        self.assertEqual(w[0], np.float32(0.25 * 113))
        self.assertEqual(w[16], np.float32(0.25 * -127))
        self.assertEqual(w[1], np.float32(0.25 * -10))
        self.assertEqual(w[17], np.float32(0.25 * 1))

    def test_q8_0(self):
        block = _f16(-0.5) + np.arange(-16, 16, dtype=np.int8).tobytes()
        w = codecs.decode_q8_0(np.frombuffer(block, np.uint8))
        np.testing.assert_array_equal(w, np.float32(-0.5 * np.arange(-16, 16)))

    def test_q5_k(self):
        # Sub-block 0: sc = 2, m = 1; sub-block 4 (the high-bit packing): sc = 0x20 | 3, m = 0x10 | 4.
        scales = bytearray(12)
        scales[0], scales[4] = 2 | (2 << 6), 1  # q[0] bits 6-7 = 2: high bits of sub-block 4's sc
        scales[8] = 3 | (4 << 4)
        scales[4] |= 1 << 6  # q[4] bits 6-7 = 1: high bits of sub-block 4's min
        qh = bytearray(32)
        qh[0] = 0b0000_0001 | 0b0001_0000  # weight 0 (bit 0) and weight 128 (bit 4, chunk 2) +16
        qs = bytearray(128)
        qs[0] = 0x07  # weight 0 low nibble 7
        qs[64] = 0x05  # weight 128 low nibble 5
        block = _f16(0.5) + _f16(0.25) + bytes(scales) + bytes(qh) + bytes(qs)
        w = codecs.decode_q5_k(np.frombuffer(block, np.uint8))
        self.assertEqual(w[0], np.float32(0.5 * 2 * (7 + 16) - 0.25 * 1))
        self.assertEqual(w[1], np.float32(-0.25 * 1))
        sc4, m4 = 3 | (2 << 4), 4 | (1 << 4)
        self.assertEqual(w[128], np.float32(0.5 * sc4 * (5 + 16) - 0.25 * m4))
        self.assertEqual(w[129], np.float32(-0.25 * m4))


@unittest.skipUnless(HAVE_GGUF_PY, "gguf-py is not installed")
class CodecsAgainstGgufPy(unittest.TestCase):
    def test_random_blocks_bit_exact(self):
        from gguf import GGMLQuantizationType, quants

        rng = np.random.default_rng(20261129)
        for codec in codecs.BLOCK:
            with self.subTest(codec=codec):
                raw = _random_blocks(codec, 100_000, rng)
                ref = quants.dequantize(
                    raw.reshape(-1), getattr(GGMLQuantizationType, codec)
                ).reshape(-1)
                self.assertTrue(_same_bits(codecs.decode(codec, raw), ref))

    def test_grids_match_gguf_py(self):
        from gguf import quants

        def gguf_grid(cls):
            cls.init_grid()
            return np.asarray(cls.grid).reshape(-1, 8)

        np.testing.assert_array_equal(gguf_grid(quants.IQ2_XXS) * 1.0, codecs._IQ2XXS)
        np.testing.assert_array_equal(gguf_grid(quants.IQ2_XS) * 1.0, codecs._IQ2XS)
        np.testing.assert_array_equal(gguf_grid(quants.IQ1_M) * 1.0, codecs._IQ1S)
        signs = np.frombuffer(quants.IQ2_XXS.ksigns, dtype=np.uint8)
        bits = (signs[:, None] >> np.arange(8)[None, :]) & 1
        np.testing.assert_array_equal(np.where(bits == 1, -1, 1), codecs._KSIGNS)
        np.testing.assert_array_equal(np.asarray(quants.IQ4_NL.kvalues), codecs._KVALUES)

    @unittest.skipUnless(HAVE_GGUF_FILES, "the Coder GGUF is not available")
    def test_sampled_real_blocks_bit_exact(self):
        from gguf import GGMLQuantizationType, quants

        model = _model()
        rng = np.random.default_rng(7)
        by_type: dict[str, list[str]] = {}
        for name, info in model.tensors.items():
            by_type.setdefault(info.type_name, []).append(name)
        for codec in codecs.BLOCK:
            names = sorted(by_type[codec])
            picks = [
                names[i] for i in rng.choice(len(names), size=min(4, len(names)), replace=False)
            ]
            for name in picks:
                with self.subTest(codec=codec, tensor=name):
                    nbytes, _ = codecs.BLOCK[codec]
                    n_blocks = model.tensors[name].nbytes // nbytes
                    starts = rng.choice(n_blocks - 64, size=64, replace=False)
                    raw = np.concatenate(
                        [np.asarray(model.raw(name, int(s) * nbytes, 64 * nbytes)) for s in starts]
                    )
                    ref = quants.dequantize(raw, getattr(GGMLQuantizationType, codec)).reshape(-1)
                    mine = codecs.decode(codec, raw)
                    self.assertTrue(_same_bits(mine, ref))
                    self.assertTrue(np.isfinite(mine).all())


@unittest.skipUnless(HAVE_ML_DTYPES, "ml_dtypes is not installed")
class StateCodecRounding(unittest.TestCase):
    def test_e4m3_and_e2m1_round_to_nearest_even(self):
        import ml_dtypes

        rng = np.random.default_rng(3)
        x = np.concatenate([rng.standard_normal(200_000) * s for s in (1e-3, 0.1, 1, 30, 300)])
        x = np.concatenate([x, np.arange(-480, 481, 0.25), np.arange(-6, 6.001, 0.125)])
        np.testing.assert_array_equal(
            state_codecs.round_e4m3(np.clip(x, -448, 448)),
            np.clip(x, -448, 448).astype(ml_dtypes.float8_e4m3fn).astype(np.float64),
        )
        y = np.clip(x, -6, 6)
        np.testing.assert_array_equal(
            state_codecs.round_e2m1(y), y.astype(ml_dtypes.float4_e2m1fn).astype(np.float64)
        )

    def test_block_codecs_match_reference_formulas(self):
        import ml_dtypes

        rng = np.random.default_rng(4)
        x = (rng.standard_normal((64, 512)) * rng.choice([1e-6, 1e-2, 1, 50], size=(64, 1))).astype(
            np.float32
        )
        # fp8_ue8m0: scale 2^ceil(log2(max(amax, 1e-4) / 448)) per 32, elements E4M3.
        xb = x.reshape(64, 16, 32).astype(np.float64)
        s = np.exp2(
            np.ceil(np.log2(np.maximum(np.abs(xb).max(-1, keepdims=True), np.float32(1e-4)) / 448))
        )
        expect = (xb / s).astype(ml_dtypes.float8_e4m3fn).astype(np.float64) * s
        np.testing.assert_array_equal(state_codecs.fp8_ue8m0(x, 32), expect.reshape(64, 512))
        # fp4_e4m3: scale e4m3(max(amax, 6 * 2^-9) / 6) per 16, elements E2M1 of the FP32 quotient.
        xb = x.reshape(64, 32, 16)
        amax = np.maximum(np.abs(xb).max(-1, keepdims=True), np.float32(6 * 2.0**-9))
        s = (amax / np.float32(6)).astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
        q = np.clip(xb / s, -6, 6)
        expect = q.astype(ml_dtypes.float4_e2m1fn).astype(np.float64) * s
        np.testing.assert_array_equal(state_codecs.fp4_e4m3(x, 16), expect.reshape(64, 512))


class EngramHash(unittest.TestCase):
    @staticmethod
    def _scalar_rows(consts, ids):
        """llama.cpp's formulation: u64 wrapping XOR of id * multiplier, pad for missing history."""
        mask = (1 << 64) - 1
        out = []
        for i in range(len(ids)):
            per_layer = []
            for e in range(2):
                toks = [
                    int(consts.token_map[ids[i - s]]) if i - s >= 0 else consts.pad_id
                    for s in range(4)
                ]
                mult = [int(m) for m in consts.multipliers[e]]
                rolling = (toks[0] * mult[0]) & mask
                cols = []
                for o in range(1, 4):
                    rolling ^= (toks[o] * mult[o]) & mask
                    for h in range(8):
                        c = (o - 1) * 8 + h
                        cols.append(rolling % int(consts.primes[e, c]) + int(consts.offsets[e, c]))
                per_layer.append(cols)
            out.append(per_layer)
        return np.array(out, dtype=np.int64)

    def _consts(self):
        if HAVE_GGUF_FILES:
            return engram.EngramConstants.from_gguf_metadata(_model().metadata)
        rng = np.random.default_rng(5)
        token_map = rng.integers(0, engram.COMPRESSED_VOCAB, 129280)
        token_map[:2] = [0, engram.COMPRESSED_VOCAB - 1]
        return engram.derive_constants(token_map)

    def test_hash_matches_scalar_formulation(self):
        consts = self._consts()
        rng = np.random.default_rng(6)
        ids = rng.integers(0, 129280, 300).tolist()
        np.testing.assert_array_equal(engram.hash_rows(consts, ids), self._scalar_rows(consts, ids))
        # Continuing from a history gives the same rows as hashing the whole sequence.
        np.testing.assert_array_equal(
            engram.hash_rows(consts, ids[200:], history=ids[:200]),
            engram.hash_rows(consts, ids)[200:],
        )
        rows = engram.hash_rows(consts, ids)
        self.assertTrue((rows >= 0).all() and (rows < sum(engram.NUM_EMBEDDINGS)).all())

    @unittest.skipUnless(HAVE_GGUF_FILES, "the Coder GGUF is not available")
    def test_gguf_constants_match_reference_derivation(self):
        meta = engram.EngramConstants.from_gguf_metadata(_model().metadata)
        derived = engram.derive_constants(meta.token_map)
        np.testing.assert_array_equal(meta.multipliers, derived.multipliers)
        np.testing.assert_array_equal(meta.primes, derived.primes)
        np.testing.assert_array_equal(meta.offsets, derived.offsets)
        self.assertEqual(meta.pad_id, 2)
        self.assertEqual(int(meta.primes.sum()), sum(engram.NUM_EMBEDDINGS))


@unittest.skipUnless(HAVE_GGUF_FILES and HAVE_REGEX, "needs the Coder GGUF and the regex package")
class TokenizerFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.reference.deepseek_v4_1_flash.tokenizer import Tokenizer

        cls.tok = Tokenizer.from_gguf_metadata(_model().metadata)

    def test_tokenizer_cases(self):
        cases = json.loads((FIXTURES / "tokenizer_cases.json").read_text(encoding="utf-8"))["cases"]
        for case in cases:
            with self.subTest(text=case["text"][:40]):
                self.assertEqual(self.tok.encode(case["text"]), case["token_ids"])
                self.assertEqual(self.tok.decode(case["token_ids"]), case["text"])

    def test_chat_encoding_prompts(self):
        data = json.loads((FIXTURES / "chat_encoding.json").read_text(encoding="utf-8"))
        for case in data["upstream_golden"] + data["cases"]:
            with self.subTest(case=case["name"]):
                # A case with a note encodes client text literally, which needs the encoder's
                # spans; its ids still decode to the prompt.
                if "note" not in case:
                    self.assertEqual(self.tok.encode(case["prompt"]), case["token_ids"])
                self.assertEqual(self.tok.decode(case["token_ids"]), case["prompt"])
                self.assertEqual(case["token_ids"][0], 0)  # BOS from the encoder


if __name__ == "__main__":
    unittest.main()
