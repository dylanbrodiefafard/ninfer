import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.reference.deepseek_v4_1_flash import engram_scale_index
from tools.reference.deepseek_v4_1_flash.engram_hot_compare import hits_for_scale
from tools.reference.deepseek_v4_1_flash.engram_hot_rank import (
    evaluate_runs,
    load_messages,
    sessions,
    spans,
    traffic_source,
    write_runs,
)
from tools.reference.deepseek_v4_1_flash.engram_scale_index import PAGE_BYTES, ROW_BYTES, scale_bits


class EngramHotRankTest(unittest.TestCase):
    def test_rank_blend_and_fill_without_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = []
            for i, (values, positions) in enumerate(
                [([0, 1, 2, 0, 2], 5), ([0, 0, 0, 0, 4], 4), ([0, 0, 0, 1, 0], 1)]
            ):
                path = root / f"{i}.u32"
                np.asarray(values, dtype="<u4").tofile(path)
                sources.append(SimpleNamespace(path=path, positions=positions))
            target = root / "out.u32"
            heldout = np.array([1, 2, 3, 4, 5])
            with patch("tools.reference.deepseek_v4_1_flash.engram_hot_rank.SCAN_ROWS", 2):
                runs = list(write_runs(root, sources[0], [], 0, 4, rows=5))
                self.assertEqual(evaluate_runs(runs, heldout, [2, 4], target), [8, 11])
                np.testing.assert_array_equal(np.fromfile(target, dtype="<u4"), [2, 4, 1, 0])
                runs = list(write_runs(root, sources[0], sources[1:], 0.5, 3, rows=5))
                self.assertEqual(evaluate_runs(runs, heldout, [3], target), [12])
                np.testing.assert_array_equal(np.fromfile(target, dtype="<u4"), [4, 2, 3])

    def test_scale_baseline_counts_exact_ties(self):
        pages = bytearray(2 * PAGE_BYTES)
        for row, block, bits in [(0, 1, 0xB800), (0, 7, 0x3C00), (1, 4, 0xBC00), (28, 0, 0x4000)]:
            offset = (row // 28) * PAGE_BYTES + (row % 28) * ROW_BYTES + block * 18
            pages[offset : offset + 2] = bits.to_bytes(2, "little")
        scales = scale_bits(pages, 29)
        self.assertEqual(scales[[0, 1, 28]].tolist(), [0x3C00, 0x3C00, 0x4000])
        evaluate = np.zeros(29, dtype=np.uint32)
        evaluate[[0, 1, 28]] = [3, 7, 5]
        self.assertEqual(hits_for_scale(scales, evaluate, [2, 3]), [8, 15])

    def test_resume_scale_index_after_incomplete_page(self):
        source = {"sha256": "fixture"}
        header = {
            "format": "deepseek-v4.1-engram-iq4nl",
            "version": 1,
            "rows": 29,
            "row_bytes": ROW_BYTES,
            "row_codec": "IQ4_NL",
            "page_bytes": PAGE_BYTES,
            "rows_per_page": 28,
            "pages_offset": PAGE_BYTES,
            "pages": 2,
            "source": source,
        }
        meta = json.dumps(source).encode() + b"\n"
        first_page = b"\x01\x00" * 28
        with tempfile.TemporaryDirectory() as tmp:
            table, index = Path(tmp) / "table", Path(tmp) / "index"
            body = bytearray(2 * PAGE_BYTES)
            body[:2] = b"\x01\x00"
            body[PAGE_BYTES : PAGE_BYTES + 2] = b"\x02\x00"
            table.write_bytes(json.dumps(header).encode().ljust(PAGE_BYTES, b"\0") + body)
            index.write_bytes(meta + first_page + b"\xff")
            with (
                patch.object(engram_scale_index, "ROWS", 29),
                patch.object(engram_scale_index, "CHUNK_PAGES", 1),
            ):
                engram_scale_index.scan(table, index, 1 << 30)
                engram_scale_index.scan(table, index, 1 << 30)
            self.assertEqual(index.read_bytes(), meta + first_page + b"\x02\x00")

    def test_only_allowlisted_sessions_and_no_inherited_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            past = '{"type":"message_end","message":{"role":"assistant","provider":"local","model":"work","timestamp":0,"content":"past"}}\n'
            future = '{"type":"message_end","message":{"role":"assistant","provider":"local","model":"work","timestamp":2000,"content":"future"}}\n'
            path.write_text(
                'journal preamble\n{"type":"session","timestamp":"1970-01-01T00:00:01Z"}\n'
                + past
                + future,
                encoding="utf-8",
            )
            messages = load_messages(path, {"local:work"})
            cut = datetime.fromtimestamp(1, tz=UTC)
            self.assertEqual(list(sessions(Path(tmp), [Path(tmp)])), [(cut, path.resolve())])
            decode = [text for text, kind, _ in spans(messages, cut, cut, True) if kind == "decode"]
            self.assertEqual(decode, ["future"])
            path.write_text(past + future.replace('"work"', '"other"'), encoding="utf-8")
            self.assertEqual(load_messages(path, {"local:work"}), [])

    def test_work_rollout_boundaries(self):
        cases = (
            ("2026-12-18T09:29:59-06:00", "work_1017"),
            ("2026-12-18T09:30:00-06:00", "work_1214_cal1"),
            ("2026-12-21T08:55:00-06:00", "work_1214_b"),
        )
        for stamp, source in cases:
            instant = datetime.fromisoformat(stamp)
            self.assertEqual(traffic_source(False, instant), source)
            self.assertEqual(traffic_source(True, instant), "hosted_1214")


if __name__ == "__main__":
    unittest.main()
