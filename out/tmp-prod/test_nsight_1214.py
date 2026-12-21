"""CPU checks for the production profile's guard, workload, and resume boundary."""

import contextlib
import fcntl
import io
import json
import os
import select
import shlex
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from functools import partial
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import nsight_1214 as launch
import nsight_capture_1214 as worker

TELEMETRY = "/src/out/serve/deepseek-1214/active-pack/2026-12-21T145527.358993574Z-9ed34711781c"
PRODUCTION_ARGV = [
    launch.SERVER,
    "/models/deepseek-1214-packs/active-pack/step2/superset.ninfer",
    *["--expert-profile", "decomp"],
    "--ngram-table",
    launch.ENGRAM,
    *[
        "--ngram-ram-capacity",
        "4096",
        "--expert-helper-pci",
        "0000:03:00.0",
        "--expert-helper-pci",
        "0000:16:00.0",
    ],
    *[
        "--expert-residency",
        "static",
        "--spec",
        "dspark",
        "--adaptive-draft",
        "--prefill-mode",
        "replay",
    ],
    "--expert-route-profile",
    f"{TELEMETRY}/deepseek-expert-route-profile.json",
    "--speculation-log",
    f"{TELEMETRY}/deepseek-speculation.jsonl",
    *["--host", "0.0.0.0", "--port", "8002", "--model-id", "deepseek", "--max-concurrency", "16"],
    *[
        "--max-context",
        "262144",
        "--kv-capacity",
        "2970000",
        "--kv-ram-capacity",
        "6144",
        "--kv-ram-system-prompts",
        "16",
    ],
    *[
        "--default-thinking-token-budget",
        "8192",
        "--pending-timeout-ms",
        "900000",
        "--default-max-tokens",
        "32768",
    ],
    *[
        "--temperature",
        "1.0",
        "--top-p",
        "1.0",
        "--no-p-less-sampling",
        "--request-log-jsonl",
        "/dev/fd/3",
    ],
]
CID = "c" * 64
PINS = ("sha256:" + "a" * 64, "b" * 64, "d" * 64)
OVERRIDE = launch.ServerBuild("deepseek-main", "1" * 40, "f" * 64)


def write_manifest(incidents, pack, stamp):
    incident = incidents / pack / stamp
    incident.mkdir(parents=True)
    argv = [
        arg.replace("active-pack", pack).replace(Path(TELEMETRY).name, stamp)
        for arg in PRODUCTION_ARGV
    ]
    manifest = incident / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "pack": pack,
                "start_time_utc": stamp,
                "artifact_path": argv[1],
                "server_argv": argv,
                "image_id": PINS[0],
                "server_sha256": PINS[1],
                "artifact_sha256": PINS[2],
                "engram_sha256": launch.ENGRAM_SHA,
                "build_volume": launch.BUILD_VOLUME,
                "build_subpath": launch.BUILD_SUBPATH,
            }
        )
    )
    return manifest


# Fake Docker maps the lock binds to host paths and runs the real entrypoint with
# a CPU-only workload in place of the Nsight boot script.
FAKE_COMMAND = r"""
import json
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
root = Path(os.environ["NSIGHT_TEST_ROOT"])
args = sys.argv[1:]
cid = "c" * 64
match Path(sys.argv[0]).name, args:
    case "docker", ["ps", "-q", "--filter", _]:
        pass
    case "docker", ["create", "--cidfile", path, *_]:
        Path(path).write_text(cid)
        (root / "present").touch()
    case "docker", ["start", target] if target == cid:
        launch, = root.glob("attempt-*/launch.json")
        assert (launch.parent / "container-id").read_text() == target
        (root / "guard-pid").write_text(str(os.getppid()))
        create = json.loads(launch.read_text())["create"]
        mounts = dict((dest, src) for arg in create if arg.startswith("type=bind,")
                      for _, src, dest, *_ in [arg.split(",")])
        entry = create[create.index("-ec"):]
        entry[3:6] = [str(launch.parent / "console.log"),
                      *(mounts[f"dst={lock}"].removeprefix("src=") for lock in entry[4:6])]
        assert entry[9] == "/incident/heartbeat"
        entry[9] = str(launch.parent / "heartbeat")
        entry[11:] = ['sleep 300 & echo $! > "$1/worker-pid"; touch "$1/started"; '
                      'while [ -e "$1/present" ]; do sleep .05; done', "sh", str(root)]
        watchdog = subprocess.Popen(["/bin/sh", *entry], start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
        (root / "watchdog-pid").write_text(str(watchdog.pid))
    case "docker", ["exec", target, "python3", "-B", _, "capture", cell, _] if target == cid:
        (root / f"captured-{cell}").touch()
    case "docker", ["stop", "--time", "60", target] if target == cid:
        if (root / "docker-fails").exists():
            sys.exit("stop unavailable")
        try:
            fd = os.pidfd_open(int((root / "watchdog-pid").read_text()))
        except ProcessLookupError:
            pass
        else:
            try:
                with suppress(ProcessLookupError):
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                assert select.select([fd], [], [], 5)[0] == [fd]
            finally:
                os.close(fd)
        (root / "stopped").touch()
    case "docker", ["rm", target] if target == cid:
        assert (root / "stopped").exists()
        if (root / "plain-rm-fails").exists():
            sys.exit("plain removal unavailable")
        (root / "present").unlink()
        (root / "removal").touch()
    case "docker", ["rm", "-f", target] if target == cid:
        if (root / "docker-fails").exists():
            sys.exit("force removal unavailable")
        (root / "present").unlink(missing_ok=True)
        (root / "force-removal").touch()
    case "docker", ["container", "ls", "--all", "--no-trunc", "--filter", target, "--format", "{{.ID}}"] if target == f"id={cid}":
        (root / "checked-id").touch()
        if (root / "query-hangs").exists():
            time.sleep(30)
        if (root / "present").exists():
            print(cid)
    case "nvidia-smi", [device, "--query-compute-apps=pid", "--format=csv,noheader,nounits"] if device.startswith("--id=GPU-"):
        (root / "checked-primary").touch()
        if (root / "primary-busy").exists():
            print("12345")
    case "amd-smi", ["process", "-g", "0000:03:00.0", "0000:16:00.0", "--json"]:
        empty = [{"process_info": "No running processes detected"}]
        busy = [{"process_info": {"pid": 12345}}] if (root / "helper-busy").exists() else empty
        print(json.dumps([{"gpu": 0, "process_list": empty}, {"gpu": 1, "process_list": busy}]))
        (root / "checked-helpers").touch()
    case _:
        sys.exit(f"unexpected command: {sys.argv}")
"""

CLIENT = r"""
import signal
import sys
import time
from pathlib import Path
import nsight_1214 as launch

root = Path(sys.argv[1])
launch.LOCKS = (root / "queue.lock", root / "gpu.lock")
launch.HEARTBEAT_INTERVAL = 0.05

mode = sys.argv[2]

def ready(_cid):
    while not (root / "started").exists():
        time.sleep(0.02)
    if mode == "bounded":
        raise launch.LaunchError("startup failed")
    if mode == "too-short":
        time.sleep(1.3)
    elif mode != "complete":
        time.sleep(30)

launch.wait_ready = ready
launch.publish_capture = lambda *_: None  # The fake capture command has no report to analyze.
until = None
cells = launch.CELLS
if mode == "deadline":
    cells = {"c1": launch.CELLS["c1"]._replace(timeout=1)}
    until = time.time() + 2
elif mode == "too-short":
    cells = {"c6-190k": launch.CELLS["c6-190k"]._replace(timeout=2)}
    until = time.time() + 3
if mode in ("bounded", "hard-timeout"):
    launch.CLEANUP_GRACE = 1
if mode == "hard-timeout":
    cells = {"c1": launch.CELLS["c1"]._replace(timeout=1)}
    launch.READY_TIMEOUT = 1
signal.signal(signal.SIGTERM, launch.interrupted)
signal.signal(signal.SIGALRM, launch.stop_at_deadline)
if mode == "deadline":
    signal.setitimer(signal.ITIMER_REAL, until - time.time())
manifest = root / "incidents/active-pack/2026-12-21T145527.358993574Z-9ed34711781c/manifest.json"
manifest.parent.mkdir(parents=True)
manifest.touch()
try:
    launch.run_attempt(
        launch.Campaign(root, cells), ["/server", "/artifact"], "/telemetry", root / "artifact",
        ("image", "server", "pack"), until, manifest,
    )
except launch.LaunchError as exc:
    sys.exit(str(exc))
"""


class WorkloadTest(unittest.TestCase):
    def stream(self, cell, index, cached_tokens):
        chunks = [b'data: {"choices":[{"delta":{"content":"text"}}],"usage":null}\n\n'] * 4
        if cached_tokens is not None:
            usage = {
                "usage": {
                    "prompt_tokens": 88,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                }
            }
            chunks.append(f"data: {json.dumps(usage)}\n\n".encode())
        chunks.append(b"data: [DONE]\n\n")
        response = io.BytesIO(b"".join(chunks))
        response.status = 200
        ready = threading.Event()
        with patch.object(worker.http.client, "HTTPConnection") as connect:
            conn = connect.return_value
            conn.getresponse.return_value = response
            result = worker.stream_request(
                worker.request_body(cell, index), threading.Barrier(1), ready, threading.Event()
            )
        self.assertEqual(result, (4, [88, cached_tokens]))
        self.assertTrue(ready.is_set())
        method, path, payload, _ = conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        return json.loads(payload)

    def test_request_shape_and_cold_prefixes(self):
        prefixes = set()
        for cell in worker.CELLS.values():
            if cell.context:
                continue
            for index in range(cell.concurrency):
                body = self.stream(cell, index, 0)
                self.assertNotIn("cache_write", body)
                self.assertEqual(body["ninfer"], {"cache_write": False})
                self.assertIs(body["ninfer"]["cache_write"], False)
                self.assertIs(body["stream_options"]["include_usage"], True)
                prefix = body["messages"][0]["content"].split(". ", 1)[0]
                self.assertNotIn(prefix, prefixes)
                prefixes.add(prefix)
        cell = worker.CELLS["c8"]
        self.assertEqual(self.stream(cell, 0, 0), self.stream(cell, 0, 0))

    def test_missing_usage_fails_the_stream(self):
        with self.assertRaisesRegex(RuntimeError, "without prompt usage"):
            self.stream(worker.CELLS["c1"], 0, None)

    def test_long_captures_prime_same_system_prefix_and_verify_every_hit(self):
        def check(name, stage):
            cell = worker.CELLS[name]
            system = next(worker.archive_sections(cell.context))
            streams = []
            traced = threading.Event()
            calls = []

            def scrape(url, **_kwargs):
                calls.append(url)
                raise ConnectionRefusedError("no metrics")

            def stream(body, gate, ready, _stop, **_kwargs):
                streams.append(body)
                self.assertEqual(body["messages"][0], {"role": "system", "content": system})
                if gate is None:
                    self.assertEqual(len(streams), 1)
                    self.assertEqual(body["ninfer"], {"cache_write": True})
                    self.assertEqual(body["max_tokens"], 1)
                    return 1, [cell.context, 0]
                self.assertEqual(body["ninfer"], {"cache_write": False})
                self.assertEqual(body["max_tokens"], 768)
                gate.wait(timeout=5)
                ready.set()
                self.assertTrue(traced.wait(timeout=5))
                return 4, [cell.context, cell.context - 100]

            def nsys(operation, *_args):
                calls.append(operation)
                if operation == "stop":
                    for suffix in (".sqlite", ".nsys-rep"):
                        (stage / f"capture{suffix}").write_text("fixture")
                    traced.set()

            with (
                patch.object(worker, "long_prefix", return_value=system),
                patch.object(worker, "stream_request", side_effect=stream),
                patch.object(worker, "nsys", side_effect=nsys),
                patch.object(worker, "urlopen", side_effect=scrape),
                patch.object(worker, "CAPTURE_SECONDS", 0),
            ):
                worker.capture(name, stage / "capture", worker.CELLS)
            # Both scrapes fail, and the capture still flushes below.
            url = f"http://127.0.0.1:{worker.PORT}/metrics"
            self.assertEqual(calls, [url, "start", url, "stop"])
            self.assertEqual(len({body["messages"][1]["content"] for body in streams}), 7)
            self.assertEqual(
                json.loads((stage / "flushed").read_text()),
                [[cell.context, cell.context - 100]] * 6,
            )
            with self.assertRaisesRegex(ValueError, "shared prefix reuse"):
                worker.validate_usage(cell, cell.context, 0)
            with self.assertRaisesRegex(ValueError, "prompt tokens"):
                worker.validate_usage(cell, cell.context // 2, cell.context // 2)

        for name in ("c6-100k", "c6-190k"):
            with self.subTest(cell=name), tempfile.TemporaryDirectory() as directory:
                check(name, Path(directory))

    def test_long_context_sizing_uses_served_token_count(self):
        def count(body):
            return len(body["messages"][0]["content"]) // 4 + 113

        with patch.object(worker, "count_prompt_tokens", side_effect=count):
            for cell in (worker.CELLS["c6-100k"], worker.CELLS["c6-190k"]):
                prefix = worker.long_prefix(cell)
                self.assertTrue(
                    worker.near_context(cell, count(worker.request_body(cell, 0, prefix)))
                )
                self.assertEqual(prefix, worker.long_prefix(cell))


class AttributionTest(unittest.TestCase):
    def test_sqlite_round_attribution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.sqlite"
            with contextlib.closing(sqlite3.connect(path)) as db, db:
                db.executescript("""
                    CREATE TABLE StringIds(id, value);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                        start,end,correlationId,shortName,gridX,gridY,demangledName);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,correlationId,nameId,globalTid);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,correlationId,copyKind,bytes,streamId);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start,end);
                    CREATE TABLE NVTX_EVENTS(start,end,text,textId);
                """)
                names = {}

                def symbol(name):
                    if name not in names:
                        names[name] = len(names) + 1
                        db.execute("INSERT INTO StringIds VALUES (?,?)", (names[name], name))
                    return names[name]

                def api(start, end, corr, name):
                    db.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,1)",
                        (start, end, corr, symbol(name)),
                    )

                def kernel(start, end, corr, name, x=1, y=1, *, signature=None):
                    db.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)",
                        (start, end, corr, symbol(name), x, y, symbol(signature or name)),
                    )

                def projection(start, end, name, x, template_args):
                    kernel(
                        base + start,
                        base + end,
                        corr,
                        name,
                        x,
                        signature=f"void {name}<S8A8Q5kWeights, {template_args}>(S8A8LinearArgs)",
                    )

                def copy(start, end, corr, kind, size):
                    db.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,7)",
                        (start, end, corr, kind, size),
                    )

                for i, (base, settle, width) in enumerate(
                    ((0, 1000, 1), (1000, 3000, 1), (3000, 6000, 2), (6000, None, 2))
                ):
                    corr = 100 * (i + 1)
                    api(base + 100, base + 104, corr, "cudaGraphLaunch_v10000")
                    if width == 2:
                        api(base + 10, base + 15, corr - 1, "cudaGraphLaunch_v10000")
                        kernel(base + 20, base + 50, corr - 1, "iq_down_decode_kernel")
                        kernel(base + 50, base + 60, corr - 1, "dspark_draft_merge_kernel")
                        kernel(base + 390, base + 395, corr, worker.ACCEPT, 6, width)
                    for layer in range(40):
                        start = base + 200 + layer * 3
                        kernel(start, start + 2, corr, worker.JOIN, 6 * width)
                    if settle is None:
                        continue
                    for j in range(3):
                        start = base + 400 + 4 * j
                        commit_corr = corr if width == 1 else corr + j + 1
                        if width > 1:
                            api(start - 1, start, commit_corr, "cudaLaunchKernel_v7000")
                        kernel(start, start + 2, commit_corr, worker.COMMIT)
                    api(base + 440, base + 444, corr + 4, "cudaMemcpyAsync_v3020")
                    copy(base + 450, base + 460, corr + 4, 2, 24)
                    api(base + 445, settle, corr + 5, "cudaStreamSynchronize_v3020")
                    size = 6 * width * 3456
                    copy(base + 105, base + 109, corr, 1, size + 1)
                    copy(base + 110, base + 120, corr, 1, size)
                    if width == 1:  # Missing one upload in the verify export is not a zero.
                        copy(base + 135, base + 145, corr, 1, size)
                    kernel(base + 120, base + 130, corr, "engram_activation_kernel")
                    kernel(base + 125, base + 150, corr, "sparse_mqa_attention_kernel")
                    kernel(base + 150, base + 160, corr, "iq_gate_up_decode_kernel")
                    kernel(base + 320, base + 330, corr, "moe_group_kernel")
                    kernel(base + 325, base + 335, corr, "moe_merge_kernel")
                    linear = "s8_a8_linear_kernel"
                    staged = "s8_a8_staged_kernel"
                    if width == 1:
                        projection(335, 345, linear, 288, "(int)1, (int)10, float, (bool)0")
                        projection(355, 365, linear, 320, "(int)1, (int)10, float, (bool)1")
                        projection(365, 375, linear, 320, "(int)1, (int)10, float, (bool)0")
                    else:
                        projection(335, 340, staged, 36, "(int)5, (int)4, (int)2, float")
                        projection(340, 345, staged, 36, "(int)5, (int)4, (int)2, float")
                        projection(355, 365, staged, 40, "(int)5, (int)8, (int)1, float")
                        projection(365, 375, staged, 80, "(int)5, (int)4, (int)2, float")
                    producer = "i8g32_produce_kernel"
                    kernel(
                        base + 345,
                        base + 355,
                        corr,
                        producer,
                        signature=f"void {producer}<(I8G32ProducerLaunch)1, I8G32ClampedSwigluSource>",
                    )
                    kernel(
                        base + 375,
                        base + 380,
                        corr,
                        producer,
                        signature=f"void {producer}<(I8G32ProducerLaunch)0, I8G32Fp32Source>",
                    )
                    db.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?,?)",
                        (base + 180, base + 190),
                    )
                    if width > 1:
                        db.execute(
                            "INSERT INTO NVTX_EVENTS VALUES (?,?,NULL,?)",
                            (base + 85, base + 95, symbol("token_grammar.masks")),
                        )

            metrics = worker.analyze(path, 6)
            self.assertEqual(metrics["rounds"], 2)
            decode, verify = metrics["decode_rounds"]
            self.assertEqual((decode["verify_width"], verify["verify_width"]), (1, 2))
            self.assertEqual(
                decode["share_pct"],
                {
                    "engram_compute": 0.5,
                    "engram_h2d": 1.0,
                    "engram_pre_h2d_window": 1.25,
                    "engram_pre_h2d_gpu_idle": 0.3,
                    "helper_join": 4.0,
                    "attention": 1.55,
                    "moe_expert": 2.75,
                    "sampling_dspark": 0.0,
                    "other_cuda": 0.75,
                    "gpu_idle": 89.0,
                    "gpu_idle_before_target": 5.0,
                    "grammar_masks_nvtx": 0.0,
                },
            )
            self.assertAlmostEqual(verify["share_pct"]["moe_expert"], 100 * 55 / 3000)
            self.assertAlmostEqual(verify["share_pct"]["other_cuda"], 100 * 15 / 3000)
            self.assertAlmostEqual(verify["share_pct"]["sampling_dspark"], 100 * 45 / 3000)
            self.assertAlmostEqual(verify["share_pct"]["grammar_masks_nvtx"], 100 * 10 / 3000)
            self.assertIsNone(verify["share_pct"]["engram_h2d"])
            self.assertIsNone(metrics["engram_disk_rows_per_round"])
            self.assertEqual(metrics["attribution_rounds"]["engram_h2d"], 1)
            self.assertAlmostEqual(metrics["median_round_share_pct"]["helper_join"], 10 / 3)


class ServerMetricsTest(unittest.TestCase):
    @staticmethod
    def scrape(clock, rounds, rows, disk_bytes, batches, seconds):
        def histogram(name, count, total):
            return (
                f"# TYPE {name} histogram\n"
                f'{name}_bucket{{le="0.001"}} {count // 2}\n'
                f'{name}_bucket{{le="0.0025"}} {count}\n'
                f'{name}_bucket{{le="+Inf"}} {count}\n'
                f"{name}_sum {total}\n{name}_count {count}\n"
            )

        return (
            f"{worker.SCRAPE_CLOCK} {clock}\n"
            + "".join(
                f'ninfer_engram_row_lookups_total{{outcome="{outcome}"}} {value}\n'
                for outcome, value in zip(("ram_hot", "row_cache", "disk_read"), rows, strict=True)
            )
            + f"ninfer_engram_disk_read_bytes_total {disk_bytes}\n"
            + histogram("ninfer_engram_disk_read_batch_seconds", batches, batches * 0.0005)
            + histogram(worker.GATHER, rounds, seconds)
        )

    def test_deltas_per_round_missing_series_and_bad_scrapes(self):
        with tempfile.TemporaryDirectory() as directory:
            before, after = (Path(directory) / name for name in ("before", "after"))
            self.assertEqual(worker.server_metrics_delta(before, after)["status"], "scrape failed")
            before.write_text(self.scrape(10, 100, (1000, 100, 10), 4096, 20, 0.1))
            after.write_text(self.scrape(15, 300, (5000, 500, 210), 823296, 120, 0.4))
            host = worker.server_metrics_delta(before, after)
            after.write_text("garbage\n")
            self.assertEqual(worker.server_metrics_delta(before, after)["status"], "scrape failed")
            for path in (before, after):
                path.write_text("ninfer_response_store_records 0\n")
            absent = worker.server_metrics_delta(before, after)
        self.assertEqual((host["window_seconds"], host["decode_rounds"]), (5, 200))
        self.assertEqual(host["rows_per_round"], {"ram_hot": 20, "row_cache": 2, "disk_read": 1})
        self.assertEqual(host["disk_bytes_per_round"], 4096)
        self.assertAlmostEqual(host["disk_batch"]["mean_ms"], 0.5)
        self.assertAlmostEqual(host["gather"]["ms_per_round"], 1.5)
        self.assertEqual(host["gather"]["p95_at_most_ms"], 2.5)
        self.assertIsNone(host["helper_host_join"])
        self.assertEqual(absent, {"status": "not exposed"})
        report = "\n".join(
            launch.server_metrics_summary(
                {"c4": {"server_metrics": host}, "c1": {"server_metrics": absent}}
            )
        )
        self.assertIn(
            "| c4 | 5.000 | 200 | 20.000 / 2.000 / 1.000 | 4.000 | 0.500 | 0.500 / 2.500 | "
            "1.500 / 2.500 | — / — |",
            report,
        )
        self.assertIn("| c1 | not exposed | — |", report)


class DraftLengthTest(unittest.TestCase):
    def test_mixed_widths_rebuilds_and_ungraphed_forwards_stay_separate(self):
        """Replay K3, a K3 recapture, K5, an eager forward, K1, then K0 at C4."""
        plan = (
            # (verify width, builds a graph, launches a target graph)
            (1, False, True),
            (4, False, True),
            (4, True, True),
            (6, False, True),
            (6, False, False),
            (2, False, True),
            (1, False, True),
            (2, False, True),
        )
        kernels = []
        api = []
        dtoh = {}
        for i, (width, builds, graphed) in enumerate(plan):
            base = 1000 * i
            corr = 100 * (i + 1)
            if width > 1:
                api.append((base + 10, base + 12, corr - 1, "cudaGraphLaunch_v10000", 1))
                kernels.append((base + 20, base + 30, corr - 1, "dspark_draft_merge_kernel", 1, 1))
            if builds:
                api.append((base + 40, base + 60, corr + 9, "cudaGraphInstantiate_v12000", 1))
            if graphed:
                api.append((base + 100, base + 104, corr, "cudaGraphLaunch_v10000", 1))
            for layer in range(40):
                start = base + 200 + layer * 3
                # Eager launches have one correlation per kernel.
                join_corr = corr if graphed else 10_000 + layer
                if not graphed:
                    api.append((start - 1, start, join_corr, "cudaLaunchKernel_v7000", 1))
                kernels.append((start, start + 2, join_corr, worker.JOIN, 4 * width, 1))
            if width > 1 and graphed:
                kernels.append((base + 390, base + 395, corr, worker.ACCEPT, 4, width))
            for j in range(3):
                start = base + 400 + 4 * j
                commit = corr if width == 1 else corr + j + 1
                if width > 1:
                    api.append((start - 1, start, commit, "cudaLaunchKernel_v7000", 1))
                kernels.append((start, start + 2, commit, worker.COMMIT, 1, 1))
            if width == 1:
                api.append((base + 440, base + 444, corr + 4, "cudaMemcpyAsync_v3020", 1))
                dtoh[corr + 4] = {16}
            api.append((base + 450, base + 1000, corr + 5, "cudaStreamSynchronize_v3020", 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.sqlite"
            strings = {}

            def text(value):
                return strings.setdefault(value, len(strings) + 1)

            with contextlib.closing(sqlite3.connect(path)) as db, db:
                db.executescript("""
                    CREATE TABLE StringIds(id, value);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                        start,end,correlationId,shortName,gridX,gridY,demangledName);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,correlationId,nameId,globalTid);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,correlationId,copyKind,bytes,streamId);
                """)
                db.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)",
                    [(s, e, c, text(n), x, y, text(n)) for s, e, c, n, x, y in kernels],
                )
                db.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?)",
                    [(s, e, c, text(n), thread) for s, e, c, n, thread in api],
                )
                db.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1,2,?,2,?,1)",
                    [(c, size) for c, sizes in dtoh.items() for size in sizes],
                )
                db.executemany(
                    "INSERT INTO StringIds VALUES (?,?)", [(i, v) for v, i in strings.items()]
                )
            metrics = worker.analyze(path, 4)
        # The first interval has no start, and the one spanning the eager forward has no round.
        self.assertEqual([r["verify_width"] for r in metrics["decode_rounds"]], [4, 4, 6, 1, 2])
        self.assertEqual(metrics["ungraphed_forwards"], 1)
        self.assertEqual(
            [
                (g["draft_length"], g["rounds"], g["graph_build_rounds"], g["replayed_rounds"])
                for g in metrics["draft_lengths"]
            ],
            [(0, 1, 0, 1), (1, 1, 0, 1), (3, 2, 1, 1), (5, 1, 0, 1)],
        )
        k3 = metrics["draft_lengths"][2]
        self.assertAlmostEqual(k3["median_before_target_ms"], 1e-4)
        self.assertAlmostEqual(k3["median_target_ms"], 9e-4)
        self.assertAlmostEqual(k3["median_round_share_pct"]["sampling_dspark"], 1.5)
        metrics.update(
            prompt_tokens=[88] * 4, cached_tokens=0, server_metrics={"status": "not exposed"}
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "c4").mkdir()
            (root / "c4/metrics.json").write_text(json.dumps(metrics))
            summary = launch.summary(launch.Campaign(root, worker.OVERRIDE_CELLS, OVERRIDE))
        self.assertIn("| c4 | K3 | 1 (low-confidence) | 1 | 0.00 / 0.00 / 0.00 |", summary)
        self.assertIn("c4: 1 forwards ran without a CUDA graph", summary)
        self.assertIn(f"revision `{OVERRIDE.revision}`, SHA-256 `{OVERRIDE.sha256}`", summary)


class ServerBuildOverrideTest(unittest.TestCase):
    def test_override_changes_only_the_server_build(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            plans = [
                launch.create_argv(
                    PRODUCTION_ARGV, TELEMETRY, "/pack", pins, attempt, None, cells, override
                )
                for pins, cells, override in (
                    (PINS, worker.CELLS, None),
                    ((PINS[0], OVERRIDE.sha256, PINS[2]), worker.OVERRIDE_CELLS, OVERRIDE),
                )
            ]
        changes = {a: b for a, b in zip(*plans, strict=True) if a != b}
        boot = next(arg for arg in plans[0] if arg.startswith("\npack_sha="))
        volume = next(arg for arg in plans[0] if arg.startswith("type=volume,"))
        self.assertEqual(
            changes,
            {
                volume: volume.replace(launch.BUILD_SUBPATH, OVERRIDE.subpath),
                boot: OVERRIDE.boot_check() + boot,
                PINS[1]: OVERRIDE.sha256,
                launch.SERVER: "/build/deepseek-main/apps/ninfer-serve",
            },
        )

    def test_boot_check_requires_the_published_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "source-revision"
            check = OVERRIDE.boot_check().replace(
                "/build/deepseek-main/source-revision", str(receipt)
            )
            for text, code in (
                (f"{OVERRIDE.revision} {OVERRIDE.sha256}\n", 0),
                (f"{'0' * 40} {OVERRIDE.sha256}\n", 1),
            ):
                receipt.write_text(text)
                result = subprocess.run(["/bin/sh", "-ec", check], capture_output=True, check=False)
                self.assertEqual(result.returncode, code, result.stderr)

    def test_override_plan_identity_and_receipt(self):
        cells = worker.OVERRIDE_CELLS
        self.assertEqual(launch.campaign_estimate(cells), 3600)
        self.assertEqual(launch.campaign_timeout(cells), 5400)
        self.assertEqual((cells["c4"].concurrency, cells["c4"].context), (4, 0))
        self.assertEqual(
            len(
                {
                    launch.resume_identity(PINS, PRODUCTION_ARGV, cells, build)
                    for build in (None, OVERRIDE, OVERRIDE._replace(revision="0" * 40))
                }
            ),
            3,
        )
        with tempfile.TemporaryDirectory() as directory:
            campaign = launch.Campaign(Path(directory), cells, OVERRIDE)
            stage = campaign.root / "attempt-test/c4"
            stage.mkdir(parents=True)
            (stage / "flushed").write_text(json.dumps([[88, 0]] * 4))
            metrics = dict(
                draft_lengths=[],
                ungraphed_forwards=0,
                server_metrics={"status": "not exposed"},
                rounds=42,
                mean_ms=12,
                median_ms=11,
                p95_ms=15,
                median_round_share_pct={},
                attribution_rounds={},
            )
            with patch.object(launch, "analyze", return_value=metrics):
                launch.resume_captures(campaign)
            saved = json.loads((campaign.root / "c4/metrics.json").read_text())
        self.assertEqual(saved["server_build_override"], OVERRIDE._asdict())


class LauncherTest(unittest.TestCase):
    def test_dry_run_refuses_production_or_prints_read_only_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "models/deepseek-1214-packs/profile-pack/step2/superset.ninfer"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"pack")
            engram = root / "engram"
            engram.write_bytes(b"engram")
            libs = root / "libs"
            libs.mkdir()
            for library in ("libdw.so.1", "libelf.so.1"):
                (libs / library).write_bytes(b"library")
            record = {
                "status": "PASS",
                "artifact": {"sha256": "a" * 64},
                "executable": {
                    "server_sha256": "b" * 64,
                    "image_id": "sha256:" + "c" * 64,
                    "build_dir": launch.BUILD,
                },
            }
            stage = (
                root
                / f"out/worktrees/{launch.BUILD_SUBPATH}/out/tmp-vw/runs/max-profile-pack/step3"
            )
            stage.mkdir(parents=True)
            (stage / "verdict.record").write_text(json.dumps(record))
            (stage / "verdict").hardlink_to(stage / "verdict.record")

            incidents = root / "incidents"
            manifest = write_manifest(incidents, "active-pack", Path(TELEMETRY).name)
            older = write_manifest(
                incidents, "profile-pack", "2026-12-20T145527.000000000Z-9ed34711781c"
            )

            live_argv = list(PRODUCTION_ARGV)

            def read_only(*args):
                match args[:2]:
                    case ("ps", "-q"):
                        return "id" if launch.PROD in args[-1] else ""
                    case ("container", "inspect"):
                        self.assertEqual(args[-1], launch.PROD)
                        return "\n".join(map(json.dumps, (CID, True, ["wrapper"] * 9 + live_argv)))
                    case ("volume" | "image", "inspect"):
                        return args[-1]
                    case _:
                        self.fail(f"dry-run issued a mutating command: {args}")

            cli = [
                "nsight-1214.sh",
                "--pack",
                "profile-pack",
                "--dry-run",
                "--production-manifest",
                str(manifest),
            ]
            output = io.StringIO()
            with (
                patch.multiple(
                    launch,
                    CHECKOUT=root,
                    INCIDENTS=incidents,
                    ENGRAM_HOST=engram,
                    LIBS=libs,
                    docker=read_only,
                ),
                patch("sys.argv", cli),
                patch.object(launch.time, "time", return_value=0),
                contextlib.redirect_stdout(output),
            ):
                with self.assertRaisesRegex(launch.LaunchError, "running; refusing"):
                    launch.main()
                cli.append("--stop-prod")
                with self.assertRaisesRegex(launch.LaunchError, "--pack must match"):
                    launch.main()
                cli[-2] = str(older)
                with self.assertRaisesRegex(
                    launch.LaunchError, "not the latest production manifest"
                ):
                    launch.main()
                cli[-2] = str(manifest)
                cli.extend(["--pack-override", "profile-pack"])
                live_argv.append("--other")
                with self.assertRaisesRegex(launch.LaunchError, "argv differs"):
                    launch.main()
                live_argv.pop()
                launch.main()
                cli.extend(["--until", "23:59"])
                launch.main()
                default_plan = output.getvalue()
                cli.extend(["--server-build-override", *OVERRIDE])
                launch.main()
            override_plan = output.getvalue().removeprefix(default_plan)
            # The live server is still checked against, and restarted from, the manifest.
            self.assertIn(f"Would stop: docker stop --time 60 {CID}", override_plan)
            self.assertIn("Pending: c4, c1, c8, c12, c6-100k, c6-190k\n", override_plan)
            self.assertIn(shlex.join([OVERRIDE.server, *PRODUCTION_ARGV[1:]]), override_plan)
            self.assertNotIn(shlex.join(PRODUCTION_ARGV), override_plan)
            plan = default_plan
            self.assertNotIn("Server build override", plan)
            self.assertIn("Pending: c1, c8, c12, c16, c6-100k, c6-190k\n", plan)
            self.assertIn(f"Would stop: docker stop --time 60 {CID}", plan)
            self.assertIn("--pack active-pack --execute", plan)
            self.assertIn("--network none", plan)
            self.assertIn("Campaign estimate: 3600 seconds before margin", plan)
            self.assertIn("Container timeout: 5400 seconds from startup", plan)
            self.assertRegex(plan, r"Capture cutoff: \d{4}-\d{2}-\d{2} 23:59")
            self.assertIn(f"src={artifact},dst={PRODUCTION_ARGV[1]},readonly", plan)
            self.assertIn(shlex.join(PRODUCTION_ARGV), plan)
            self.assertNotIn("--network-alias", plan)
            self.assertFalse((root / "profiles").exists())

    def test_same_pack_reuses_every_production_arg_with_private_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            manifest = write_manifest(attempt, "active-pack", Path(TELEMETRY).name)
            argv, telemetry, pins = launch.production_invocation(manifest)
            command = launch.create_argv(
                argv, telemetry, attempt / "artifact", pins, attempt, 0, worker.CELLS
            )
            self.assertEqual(command[-len(PRODUCTION_ARGV) :], PRODUCTION_ARGV)
            binds = [value for flag, value in pairwise(command) if flag == "--mount"]
            self.assertIn(f"type=bind,src={launch.LOCKS[0]},dst=/locks/gpu-queue,readonly", binds)
            self.assertIn(f"type=bind,src={launch.LOCKS[1]},dst=/locks/gpu,readonly", binds)
            self.assertEqual(
                [bind for bind in binds if f"dst={TELEMETRY}" in bind],
                [f"type=bind,src={attempt / 'telemetry'},dst={TELEMETRY}"],
            )

    def wait_for(self, predicate):
        deadline = time.monotonic() + 12
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail("timed out waiting for guard progress")
            time.sleep(0.02)

    def check_locks_held(self, root):
        for name in ("queue.lock", "gpu.lock"):
            with (root / name).open("a") as fd, self.assertRaises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def locks_available(self, root):
        with contextlib.ExitStack() as stack:
            for name in ("queue.lock", "gpu.lock"):
                fd = stack.enter_context((root / name).open("a"))
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
        return True

    def fake_commands(self, root):
        for name in ("docker", "nvidia-smi", "amd-smi"):
            script = root / name
            script.write_text(f"#!{sys.executable}\n{FAKE_COMMAND}")
            script.chmod(0o700)
        return dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", NSIGHT_TEST_ROOT=str(root))

    @contextlib.contextmanager
    def client(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with subprocess.Popen(
                [sys.executable, "-B", "-c", CLIENT, directory, mode],
                cwd=Path(launch.__file__).parent,
                env=self.fake_commands(root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                try:
                    yield root, proc
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    for marker in ("present", "docker-fails", "primary-busy", "helper-busy"):
                        (root / marker).unlink(missing_ok=True)
                    self.wait_for(partial(self.locks_available, root))

    def watchdog_argv(self, root, until, *boot):
        paths = [root / name for name in ("queue.lock", "gpu.lock", "heartbeat")]
        for path in paths:
            path.touch()
        queue, gpu, heartbeat = map(str, paths)
        return [
            "/bin/sh",
            "-ec",
            launch.ENTRYPOINT,
            "sh",
            str(root / "console.log"),
            queue,
            gpu,
            launch.WATCHDOG,
            until,
            "30",
            heartbeat,
            "60",
            *boot,
        ]

    def test_watchdog_sigkill_leaves_both_locks_with_the_sleeping_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = self.watchdog_argv(
                root, "", 'echo $$ > "$1/pid"; exec sleep 30', "sh", directory
            )
            with subprocess.Popen(argv) as watchdog:
                try:
                    pid_file = root / "pid"
                    self.wait_for(
                        lambda: pid_file.exists() and pid_file.read_text().strip().isdigit()
                    )
                    pid = int(pid_file.read_text())
                    child = os.pidfd_open(pid)
                    try:
                        self.wait_for(
                            lambda: Path(f"/proc/{pid}/comm").read_text().strip() == "sleep"
                        )
                        watchdog.kill()
                        self.assertEqual(watchdog.wait(timeout=5), -signal.SIGKILL)
                        self.assertFalse(select.select([child], [], [], 0)[0])
                        self.check_locks_held(root)
                    finally:
                        with contextlib.suppress(ProcessLookupError):
                            signal.pidfd_send_signal(child, signal.SIGKILL)
                        try:
                            self.assertEqual(select.select([child], [], [], 5)[0], [child])
                        finally:
                            os.close(child)
                    self.assertTrue(self.locks_available(root))
                finally:
                    watchdog.kill()
                    watchdog.wait(timeout=5)

    def test_client_kill_triggers_removal_and_idle_verification(self):
        with self.client("hold") as (root, proc):
            (root / "docker-fails").touch()
            (root / "primary-busy").touch()
            (root / "helper-busy").touch()
            self.wait_for((root / "started").exists)
            guard = os.pidfd_open(int((root / "guard-pid").read_text()))
            try:
                proc.kill()
                self.wait_for((root / "checked-id").exists)
                self.check_locks_held(root)
                self.assertFalse((root / "checked-primary").exists())
                (root / "docker-fails").unlink()
                self.wait_for((root / "checked-primary").exists)
                self.wait_for(partial(self.locks_available, root))
                self.assertTrue((root / "removal").exists())
                self.assertFalse((root / "force-removal").exists())
                self.assertFalse((root / "present").exists())
                self.assertFalse((root / "checked-helpers").exists())
                (root / "primary-busy").unlink()
                self.wait_for((root / "checked-helpers").exists)
                (root / "helper-busy").unlink()
                self.assertEqual(select.select([guard], [], [], 5)[0], [guard])
            finally:
                os.close(guard)

    def test_surviving_client_falls_back_to_force_removal_if_plain_removal_fails(self):
        with self.client("hold") as (root, proc):
            self.wait_for((root / "started").exists)
            self.check_locks_held(root)
            (root / "plain-rm-fails").touch()
            os.kill(int((root / "guard-pid").read_text()), signal.SIGKILL)
            proc.terminate()
            _, stderr = proc.communicate(timeout=5)
            self.assertIn("cleanup guard exited unexpectedly", stderr)
            self.assertTrue((root / "stopped").exists())
            self.assertTrue((root / "force-removal").exists())
            self.assertTrue((root / "checked-helpers").exists())
            self.wait_for(partial(self.locks_available, root))

    def test_watchdog_hard_timeout_without_guard_or_working_docker(self):
        with self.client("hard-timeout") as (root, proc):
            (root / "docker-fails").touch()
            self.wait_for((root / "started").exists)
            self.check_locks_held(root)
            os.kill(int((root / "guard-pid").read_text()), signal.SIGKILL)
            proc.terminate()
            _, stderr = proc.communicate(timeout=5)
            self.assertIn("cleanup guard exited unexpectedly", stderr)
            self.assertIn(f"docker rm -f {CID}", stderr)
            self.wait_for(partial(self.locks_available, root))
            self.assertTrue((root / "present").exists())
            (log,) = root.glob("attempt-*/console.log")
            self.assertIn("Container deadline reached", log.read_text())

    def test_watchdog_kills_workload_and_releases_locks_on_stale_heartbeat(self):
        with self.client("hold") as (root, proc):
            self.wait_for((root / "started").exists)
            (heartbeat,) = root.glob("attempt-*/heartbeat")
            initial = heartbeat.stat().st_mtime_ns
            self.wait_for(lambda: heartbeat.stat().st_mtime_ns > initial)
            self.check_locks_held(root)
            worker = os.pidfd_open(int((root / "worker-pid").read_text()))
            try:
                os.kill(int((root / "guard-pid").read_text()), signal.SIGKILL)
                proc.kill()
                proc.wait(timeout=5)
                stale = time.time() - 61
                os.utime(heartbeat, (stale, stale))
                self.wait_for(partial(self.locks_available, root))
                self.assertEqual(select.select([worker], [], [], 5)[0], [worker])
            finally:
                os.close(worker)
            self.assertFalse((root / "removal").exists())
            (log,) = root.glob("attempt-*/console.log")
            self.assertIn("Host heartbeat expired", log.read_text())

    def test_cleanup_cutoff_does_not_release_either_live_container_lock(self):
        with self.client("bounded") as (root, proc):
            (root / "docker-fails").touch()
            (root / "query-hangs").touch()
            self.wait_for((root / "checked-id").exists)
            _, stderr = proc.communicate(timeout=5)
            self.assertIn("cleanup not verified", stderr)
            self.assertIn(f"docker rm -f {CID}", stderr)
            self.assertTrue((root / "present").exists())
            self.check_locks_held(root)

    def test_scheduled_cutoff_enforces_cleanup(self):
        with self.client("deadline") as (root, proc):
            self.wait_for((root / "started").exists)
            _, stderr = proc.communicate(timeout=5)
            self.assertIn("--until reached", stderr)
            self.assertTrue((root / "removal").exists())
            self.assertFalse((root / "force-removal").exists())
            self.assertFalse((root / "present").exists())
            self.assertTrue((root / "checked-helpers").exists())
            self.wait_for(partial(self.locks_available, root))
            # Exercise the container cutoff separately from the host alarm and guard.
            argv = self.watchdog_argv(root, str(time.time() + 0.3), "exec sleep 30")
            result = subprocess.run(argv, timeout=3, check=False)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Container deadline reached", (root / "console.log").read_text())

    def test_capture_admission_with_and_without_cutoff(self):
        self.assertEqual(launch.campaign_timeout({"c1": worker.CELLS["c1"]}), 1485)
        self.assertEqual(launch.campaign_timeout({"c6-190k": worker.CELLS["c6-190k"]}), 2700)
        self.assertEqual(launch.campaign_timeout(worker.CELLS), 5400)
        with patch.object(launch.time, "time", return_value=0):
            launch.require_capture_window(721, "c6-100k", worker.CELLS["c6-100k"])
            with self.assertRaisesRegex(launch.LaunchError, "c6-190k"):
                launch.require_capture_window(1079, "c6-190k", worker.CELLS["c6-190k"])
            with self.assertRaisesRegex(launch.LaunchError, "c6-100k"):
                launch.require_capture_window(750, "c6-100k", worker.CELLS["c6-100k"], reserve=65)
        for mode in ("complete", "too-short"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                result = subprocess.run(
                    [sys.executable, "-B", "-c", CLIENT, str(root), mode],
                    cwd=Path(launch.__file__).parent,
                    env=self.fake_commands(root),
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                self.assertTrue((root / "started").exists(), result.stderr)
                self.assertTrue((root / "removal").exists(), result.stderr)
                self.assertFalse((root / "force-removal").exists())
                self.wait_for(partial(self.locks_available, root))
                captured = {p.name for p in root.glob("captured-*")}
                if mode == "complete":
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(captured, {f"captured-{name}" for name in worker.CELLS})
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("not enough time before --until", result.stderr)
                    self.assertFalse(captured)

    def test_resume_identity_uses_inputs_not_production_instance(self):
        identity = launch.resume_identity(PINS, PRODUCTION_ARGV, worker.CELLS)
        with tempfile.TemporaryDirectory() as directory:
            incidents = Path(directory)
            write_manifest(incidents, "active-pack", Path(TELEMETRY).name)
            newer = write_manifest(
                incidents, "active-pack", "2026-12-22T090000.000000000Z-9ed34711781c"
            )
            self.assertEqual(launch.latest_manifest(incidents), newer)
            argv, telemetry, pins = launch.production_invocation(newer)
            self.assertNotEqual(argv, PRODUCTION_ARGV)
            self.assertEqual(launch.resume_identity(pins, argv, worker.CELLS), identity)
            # Resume under the same key without substituting old paths at launch.
            self.assertEqual(
                launch.create_argv(argv, telemetry, newer, pins, incidents, None, worker.CELLS)[
                    -len(argv) :
                ],
                argv,
            )
            changed_worker = incidents / "changed_worker.py"
            changed_worker.write_bytes(launch.WORKER.read_bytes() + b"\n# Changed worker\n")
            with patch.object(launch, "WORKER", changed_worker):
                self.assertNotEqual(launch.resume_identity(PINS, argv, worker.CELLS), identity)
        image, server, pack = PINS
        self.assertNotEqual(
            launch.resume_identity(("sha256:" + "e" * 64, server, pack), argv, worker.CELLS),
            identity,
        )
        self.assertNotEqual(
            launch.resume_identity((image, "e" * 64, pack), argv, worker.CELLS), identity
        )
        self.assertNotEqual(
            launch.resume_identity((image, server, "e" * 64), argv, worker.CELLS), identity
        )
        argv[argv.index("--kv-capacity") + 1] = "2970064"
        self.assertNotEqual(launch.resume_identity(PINS, argv, worker.CELLS), identity)
        for key, value in (
            ("ENGRAM_SHA", "e" * 64),
            ("SESSION", "other-session"),
            ("CAPTURE_SECONDS", 2 * worker.CAPTURE_SECONDS),
            ("LAUNCH_TRACE_FLAGS", ("--trace=cuda", "--cuda-graph-trace=node")),
            ("START_TRACE_FLAGS", ("--sample=none", "--cpuctxsw=process-tree", "--export=sqlite")),
        ):
            with self.subTest(key=key), patch.object(launch, key, value):
                self.assertNotEqual(
                    launch.resume_identity(PINS, PRODUCTION_ARGV, worker.CELLS), identity
                )

    def test_resume_promotes_a_flushed_capture_but_ignores_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for c in (1, 8):
                stage = root / f"attempt-test/c{c}"
                stage.mkdir(parents=True)
                (stage / "capture.nsys-rep").write_bytes(b"trace")
            (root / "attempt-test/c1/flushed").write_text("[[88, 0]]\n")
            metrics = dict(
                draft_lengths=[],
                ungraphed_forwards=0,
                server_metrics={"status": "not exposed"},
                rounds=42,
                mean_ms=12,
                median_ms=11,
                p95_ms=15,
                median_round_share_pct={"helper_join": 25},
                attribution_rounds={"helper_join": 42},
            )
            with patch.object(launch, "analyze", return_value=metrics) as analyze:
                launch.resume_captures(launch.Campaign(root))
                launch.resume_captures(launch.Campaign(root))
            analyze.assert_called_once_with(root / "attempt-test/c1/capture.sqlite", 1)
            self.assertTrue((root / "c1/capture.nsys-rep").is_file())
            self.assertFalse((root / "c8").exists())
            summary = (root / "summary.md").read_text()
            self.assertIn("Prefix reuse (cached tokens, total)", summary)
            self.assertIn("| c1 | 88-88 | 0 | 42 | 12.00 / 11.00 / 15.00 |", summary)
            self.assertIn("| R9700 acquire/join | 25.00% | — |", summary)
            self.assertIn("| c6-190k | pending |", summary)

    def test_share_summary_marks_only_cells_below_thirty_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for cell, rounds in (("c6-100k", 29), ("c6-190k", 30)):
                (root / cell).mkdir()
                (root / cell / "metrics.json").write_text(
                    json.dumps(
                        dict(
                            draft_lengths=[],
                            ungraphed_forwards=0,
                            server_metrics={"status": "not exposed"},
                            rounds=rounds,
                            prompt_tokens=[launch.CELLS[cell].context],
                            cached_tokens=0,
                            mean_ms=50,
                            median_ms=50,
                            p95_ms=55,
                            median_round_share_pct={"moe_expert": 25},
                            attribution_rounds={"moe_expert": rounds},
                        )
                    )
                )
            summary = launch.summary(launch.Campaign(root))
            self.assertIn(
                "| Settled decode rounds | — | — | — | — | 29 (low-confidence) | 30 |", summary
            )
            self.assertIn("| MoE/expert kernels | — | — | — | — | 25.00% | 25.00% |", summary)

    def test_resume_rejects_unverified_cold_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "attempt-test/c1"
            stage.mkdir(parents=True)
            for receipt, error in (
                ("[]", "from every stream"),
                ("[[88, 1]]", "zero cached tokens"),
            ):
                with self.subTest(receipt=receipt):
                    (stage / "flushed").write_text(receipt)
                    with self.assertRaisesRegex(launch.LaunchError, error):
                        launch.resume_captures(launch.Campaign(root))
                    self.assertTrue((stage / "rejected").is_file())
                    self.assertFalse((root / "c1").exists())


if __name__ == "__main__":
    unittest.main()
