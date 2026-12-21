"""CPU checks for sparse-head scoring and resumable measurement files."""

import fcntl
import hashlib
import json
import os
import select
import subprocess as sp
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import max_kl_measure as measure
import numpy as np
import torch
from max_leak import write_seal
from tokenizers import Tokenizer, models
from tools.reference.deepseek_v4_1_flash.manifest_audit_1214 import CHECKPOINT_FILES
from tools.reference.deepseek_v4_1_flash.measure_math import mm
from tools.reference.deepseek_v4_1_flash.measure_stats import compare, distribution
from tools.reference.deepseek_v4_1_flash.measure_weights import ReadFiles, Source

from tools.reference.deepseek_v4_1_flash.engram import build_compressed_token_map


def source_fixture(directory):
    for name in CHECKPOINT_FILES:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    (directory / measure.SOURCE_INDEX).write_text('{"weight_map":{"x":"shard"}}')
    (directory / "shard").write_bytes(b"a")


class MeasurementTest(unittest.TestCase):
    def test_live_and_cached_head_match_forward_kl_oracle(self):
        full = torch.tensor([[3, 1, 0], [1, 0, -1], [0, 2, 1], [1, 2, 3]])
        packed = torch.tensor([[0, 1, 2], [1, 0, -1], [0, 2, 1], [0, 2, 1]])
        ref = SimpleNamespace(
            head_input=lambda state, row, count, _norm: state[row : row + count],
            mm=mm,
            compare=compare,
            distribution=distribution,
        )
        source = SimpleNamespace(weight=lambda *_args: torch.eye(3))
        quant = SimpleNamespace(dense=lambda *_args: torch.eye(3))
        sweep = SimpleNamespace(
            offset=10,
            sessions=[SimpleNamespace(offset=0, length=2), SimpleNamespace(offset=2, length=2)],
        )
        rows = np.array([10, 12, 13])
        selected = rows - sweep.offset
        scores = np.full((len(rows), 2), np.nan, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "full.npy"
            inputs = dict(view="work", rows=rows.tolist(), dtype="<f4")
            with measure.write_logits(cache, (len(rows), 3), inputs) as logits:
                head = measure.score_head(ref, logits, scores, lambda: None)
                head(
                    dict(full=full, promoted=packed),
                    sweep,
                    source,
                    quant,
                    None,
                    "cpu",
                    [],
                    None,
                    None,
                    score_rows=rows,
                )
            logits, _ = measure.read_logits(cache, (len(rows), 3), inputs)
            np.testing.assert_array_equal(logits, full[selected].numpy())
            warm_scores = np.full_like(scores, np.nan)
            head = measure.score_head(ref, logits, warm_scores, lambda: None)
            head(
                dict(promoted=packed),
                sweep,
                None,
                quant,
                None,
                "cpu",
                [],
                None,
                None,
                score_rows=rows,
            )
            np.testing.assert_array_equal(warm_scores, scores)
        p, q = (np.exp(arm[selected].numpy().astype(np.float64)) for arm in (full, packed))
        p /= p.sum(axis=1, keepdims=True)
        q /= q.sum(axis=1, keepdims=True)
        kl = (p * np.log(p / q)).sum(axis=1)
        np.testing.assert_allclose(scores[:, 0], kl, atol=1e-6)
        np.testing.assert_array_equal(scores[:, 1], [0, 1, 0])
        result = measure.summarize(scores, np.array([0, 1, 1]))
        self.assertAlmostEqual(result["mean_kl_nats"], (kl[0] + kl[1:].mean()) / 2)
        self.assertAlmostEqual(result["token_mean_kl_nats"], kl.mean())
        self.assertAlmostEqual(result["mean_top1_agreement"], 1 / 3)

    def test_interrupted_cache_and_panel_resume(self):
        campaign = measure.CAMPAIGNS[0]
        with tempfile.TemporaryDirectory() as temp, patch.object(measure, "STORE", Path(temp)):
            cache = measure.cache_path("work", "key")
            with (
                self.assertRaisesRegex(RuntimeError, "interrupted"),
                measure.write_logits(cache, (2, 3), {}) as logits,
            ):
                logits[0] = 0
                raise RuntimeError("interrupted")
            self.assertFalse(cache.exists())
            path = measure.report_path(campaign, "work")
            path.parent.mkdir()
            binding = dict(pack_seal="pack", profile="decomp")
            work = measure.Panel(dict(view="work"), None, np.array([1]), np.array([0]))
            decomp = measure.Panel(dict(view="decomp"), None, np.array([1]), np.array([0]))
            report = dict(**binding, full_cache_key=work.key, format=measure.CACHE_FORMAT)
            write_seal(path, dict(measurement=report))
            panels = dict(work=work, decomp=decomp)
            self.assertEqual(list(measure.pending(campaign, binding, panels)), ["decomp"])
            self.assertEqual(
                list(measure.pending(campaign, dict(pack_seal="new"), panels)), ["work", "decomp"]
            )

    def test_cache_requires_exact_inputs_and_published_instance(self):
        inputs = dict(
            pack_sha256="pack",
            source_sha256={"shard": "source"},
            view="work",
            rows=[1, 2],
            sessions=[["prefix", 0, 3, False]],
            harness={"commit": "head"},
            dtype="<f4",
        )
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "full.npy"
            with measure.write_logits(cache, (2, 3), inputs) as logits:
                logits[:] = 0
            self.assertIsNotNone(measure.read_logits(cache, (2, 3), inputs))
            for field, changed in dict(
                pack_sha256="other",
                source_sha256={"shard": "changed"},
                view="decomp",
                rows=[1, 3],
                sessions=[["new-prefix", 0, 3, False]],
                harness={"commit": "other"},
                dtype="<f2",
            ).items():
                with self.subTest(field=field):
                    different = inputs | {field: changed}
                    self.assertNotEqual(measure.digest_json(inputs), measure.digest_json(different))
                    self.assertIsNone(measure.read_logits(cache, (2, 3), different))
            replacement = cache.with_name("replacement.npy")
            np.save(replacement, np.ones((2, 3), dtype="<f4"))
            replacement.replace(cache)
            self.assertIsNone(measure.read_logits(cache, (2, 3), inputs))

    def test_repeated_token_reads_use_verified_snapshot(self):
        raw = np.arange(6, dtype="<u4").tobytes()
        expected = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            path = Path(temp) / "tokens.u32"
            path.write_bytes(raw)
            tokens = measure.Tokens(stack)
            session = SimpleNamespace(path=path, length=5)
            snapshot = tokens(session, expected)
            path.write_bytes(bytes(len(raw)))
            with self.assertRaisesRegex(RuntimeError, "stale numeric holdout tokens"):
                tokens(session, expected)
            for start in (0, 2, 3):
                np.testing.assert_array_equal(
                    np.fromfile(snapshot, dtype="<u4", count=2, offset=start * 4),
                    np.arange(start, start + 2),
                )

    def test_source_digest_is_not_reused_for_a_changed_shard(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            ReadFiles() as first_files,
            ReadFiles() as new_files,
        ):
            root = Path(temp)
            source_fixture(root)
            with patch.multiple(measure, SOURCE=root, STORE=root):
                before = measure.SourceInputs.open(first_files)
                first = before.digests(progress=lambda: None)
                self.assertEqual(before.digests(), first)
                (root / "shard").write_bytes(b"b")
                after = measure.SourceInputs.open(new_files)
                self.assertIsNone(after.digests())
                second = after.digests(progress=lambda: None)
                self.assertEqual(second["shard"], hashlib.sha256(b"b").hexdigest())
                self.assertNotEqual(first, second)

    def test_tokenizer_swap_changes_cache_key_but_not_open_replay(self):
        with tempfile.TemporaryDirectory() as temp, ReadFiles() as files:
            store = Path(temp)
            current, replacement, original = (store / n for n in ("current", "replacement", "old"))
            source_fixture(current)
            source_fixture(replacement)
            for directory, text in ((current, "a"), (replacement, "B")):
                tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "A": 1, text: 2}, "[UNK]"))
                tokenizer.save(str(directory / measure.TOKENIZER))
            with patch.multiple(measure, SOURCE=current, STORE=store):
                source = measure.SourceInputs.open(files)
                first = source.digests(progress=lambda: None)
                self.assertEqual(
                    first[measure.TOKENIZER],
                    hashlib.sha256((current / measure.TOKENIZER).read_bytes()).hexdigest(),
                )
                current.rename(original)
                replacement.rename(current)
                # The pathname can lead to a different Engram map while the original files
                # still have the same identities when the directory is put back.
                self.assertEqual(
                    build_compressed_token_map(current / measure.TOKENIZER)[0], [0, 1, 2]
                )
                with ReadFiles() as new_files:
                    second = measure.SourceInputs.open(new_files).digests(progress=lambda: None)
                self.assertEqual(first | {measure.TOKENIZER: second[measure.TOKENIZER]}, second)
                self.assertNotEqual(first[measure.TOKENIZER], second[measure.TOKENIZER])
                (current / measure.SOURCE_INDEX).write_text('{"weight_map":{"x":"different"}}')
                (current / "shard").write_bytes(b"b")
                replay = source.replay_directory(files)
                self.assertEqual(
                    build_compressed_token_map(replay / measure.TOKENIZER)[0], [0, 1, 1]
                )
                self.assertEqual(Source(replay, files).index, {"x": "shard"})
                self.assertEqual(files.read(replay / "shard", 0, 1), b"a")
                current.rename(replacement)
                original.rename(current)
                source.verify()

                def panel(digests):
                    return measure.Panel(
                        dict(source_sha256=digests), None, np.array([0]), np.array([0])
                    )

                self.assertNotEqual(panel(first).key, panel(second).key)

    def test_keeper_releases_both_locks_after_launcher_sigkill(self):
        script = """
import fcntl, os, sys
from contextlib import ExitStack
from pathlib import Path
from max_kl_keeper import run
from stage1 import Supervisor

root = Path(sys.argv[1])
worker = '''
import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).touch()
time.sleep(60)
'''
with ExitStack() as stack:
    files = [stack.enter_context((root / name).open('a')) for name in ('gpu1', 'gpu2')]
    for file in files:
        fcntl.flock(file, fcntl.LOCK_EX)
    run(Supervisor(root, 4, estimate=20), [sys.executable, '-c', worker, root / 'ready'],
        [file.fileno() for file in files], env=os.environ, stdout=None, progress=root / 'beat')
"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            locks = [root / name for name in ("gpu1", "gpu2")]

            def free(path):
                with path.open("a") as file:
                    try:
                        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return False
                    return True

            with (root / "log").open("w") as log:
                launcher = sp.Popen([sys.executable, "-c", script, root], stdout=log, stderr=log)
                try:
                    limit = time.monotonic() + 8
                    while not (root / "ready").is_file() and time.monotonic() < limit:
                        self.assertIsNone(launcher.poll(), (root / "log").read_text())
                        time.sleep(0.05)
                    self.assertTrue((root / "ready").is_file(), (root / "log").read_text())
                    identity = json.loads((root / "keeper.json").read_text())
                    self.assertEqual(identity["launcher"]["pid"], launcher.pid)
                    worker = identity["worker"]["pid"]
                    fd = os.pidfd_open(worker)
                    try:
                        launcher.kill()
                        launcher.wait(timeout=2)
                        self.assertEqual([free(path) for path in locks], [False, False])
                        limit = time.monotonic() + 7
                        while not all(map(free, locks)) and time.monotonic() < limit:
                            time.sleep(0.05)
                        self.assertEqual([free(path) for path in locks], [True, True])
                        self.assertEqual(select.select([fd], [], [], 0)[0], [fd])
                    finally:
                        os.close(fd)
                finally:
                    if launcher.poll() is None:
                        launcher.kill()
                        launcher.wait(timeout=2)


if __name__ == "__main__":
    unittest.main()
