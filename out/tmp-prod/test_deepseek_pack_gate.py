import contextlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import deepseek_message_checkpoint_check as messages
import deepseek_pack_gate as pack
import pytest

HERE = Path(__file__).resolve().parent
SERVED = ["/build/old/apps/ninfer-serve", "/models/03u4n", "--max-context", "262144",
          "--port", "8002", "--max-concurrency", "16", "--kv-ram-system-prompts", "16"]  # fmt: skip


def config():
    return {
        "pack": "c4-test",
        "rocr_driver_memory": True,
        "image": "sha256:" + "1" * 64,
        "engram": "/ai/engram.bin",
        "files": {
            "03u4n": {"path": "/packs/old/superset.ninfer"},
            "new": {"path": "/packs/new/superset.ninfer"},
        },
        "argv": {
            "03u4n": pack.settings(SERVED, pack.BASELINE, "ranked", "auto"),
            "new": pack.settings(SERVED, pack.CANDIDATE, "layer-balanced", "none"),
        },
        "expert_primary_pins": "none",
        "helper_margin_mib": 512,
        "placement_counts": None,
    }


def test_the_arms_differ_only_in_pack_split_and_pins():
    old, new = config()["argv"].values()
    assert old[:1] + old[2:-1] == new[:1] + new[2 : len(old) - 1]
    assert old[-2:] == ["--expert-pair-split", "ranked"]
    entries = old[old.index("--kv-ram-system-prompts") + 1]
    assert f"--kv-ram-system-prompts {entries}\n" in (HERE / "start-deepseek-1214.sh").read_text()
    assert new[-4:] == ["--expert-pair-split", "layer-balanced", "--expert-primary-pins", "none"]
    assert pack.option(new, "--max-context") == "409600"


def test_the_server_parts_run_with_the_memory_limits_of_the_start_script(tmp_path, monkeypatch):
    script = (HERE / "start-deepseek-1214.sh").read_text()
    assert f"memory_limit=({' '.join(pack.MEMORY_LIMIT)})\n" in script
    assert "--memory" not in pack.launch_argv(config(), tmp_path, "correct")
    argv = pack.launch_argv(config(), tmp_path, "startup")
    at = argv.index("--memory")
    assert tuple(argv[at : at + 4]) == pack.MEMORY_LIMIT and at < argv.index(config()["image"])

    monkeypatch.setattr(pack.MemoryWatch, "GROUP", tmp_path)
    monkeypatch.setattr(pack.gate, "run", lambda *_: "290\n")
    (tmp_path / "memory.stat").write_text(
        f"anon {24 << 30}\nshmem {1 << 30}\nkernel 0\nfile {40 << 30}\n"
    )
    (tmp_path / "memory.events").write_text("max 7\noom_kill 0\n")
    (tmp_path / "memory.swap.peak").write_text("0\n")
    with pack.MemoryWatch("startup") as watch:
        pass
    assert watch.result() == {
        "peak_gib": 25.0,
        "gpu_free_mib": 290,
        "swap_peak_bytes": 0,
        "failed_samples": 0,
    }
    with pack.MemoryWatch("speed") as timed:
        pass
    assert timed.result()["gpu_free_mib"] is None
    (tmp_path / "memory.swap.peak").write_text("4096\n")
    with pytest.raises(RuntimeError, match="swapped 4096"):
        watch.result()


def test_a_marked_pack_needs_the_margin_part_of_the_codec_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "CODEC_ROOT", tmp_path)
    monkeypatch.setattr(pack.codec, "ROOT", tmp_path)
    plan = {"rocr_driver_memory": True, "binaries": {"codec": {pack.gate.SERVER: "s"}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    for part in (*pack.CODEC_PARTS, "racecheck", "pairs"):
        (tmp_path / f"{part}.json").write_text("{}")
    (tmp_path / "program-logits.json").write_text('{"passed": true}')
    settings = config() | {"release_sha256": "s"}
    assert pack.codec_gate_missing(settings) is None
    other = settings | {"rocr_driver_memory": False}
    assert pack.codec_gate_missing(other) == "sealed with the other ROCr setting"
    assert pack.codec_gate_missing(settings | {"helper_margin_mib": 128}) == "unfinished: margin"
    (tmp_path / "margin.json").write_text("{}")
    assert pack.codec_gate_missing(settings | {"helper_margin_mib": 128}) is None


def test_a_marked_pack_runs_with_its_margin_everywhere(tmp_path, monkeypatch):
    base = pack.settings(SERVED, pack.CANDIDATE, "layer-balanced", "auto")
    marked = pack.settings(SERVED, pack.CANDIDATE, "layer-balanced", "auto", 128)
    assert marked == [*base, "--expert-helper-margin", "128"]
    launched = []

    @contextlib.contextmanager
    def workload(argv, _log, env=None):
        launched.append((argv, env))
        yield SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(pack.gate, "workload", workload)
    monkeypatch.setattr(pack.codec, "placement", lambda _: {})
    (tmp_path / "report.json").write_text("{}")
    (tmp_path / "p5.log").write_text("")
    (tmp_path / "c16-adaptive").mkdir()
    (tmp_path / "c16-adaptive.json").write_text('{"startup_s": 1}')
    monkeypatch.setattr(pack.gate, "c16_gate", lambda *_: {})
    split = {"expert_pair_split": "layer-balanced"}
    for margin in (512, 128):
        launched.clear()
        plan = config() | split | {"helper_margin_mib": margin}
        pack.run_p5(tmp_path, plan, "ranked")
        pack.engine("--x")(tmp_path, plan, None)
        given = [
            pack.option(launched[0][0], "--expert-helper-margin", "512"),
            launched[1][1].get("NINFER_DEEPSEEK_V4_1_FLASH_HELPER_MARGIN", "512"),
        ]
        assert given == [str(margin)] * 2
        log = tmp_path / "c16-adaptive/server.log"
        log.write_text(f"deepseek helper margin bytes={margin << 20}\n")
        pack.startup(tmp_path, plan, None)
        log.write_text("deepseek helper margin bytes=1\n")
        with pytest.raises(RuntimeError, match="did not start with"):
            pack.startup(tmp_path, plan, None)


@pytest.mark.parametrize("part", pack.PACK_PARTS)
def test_each_part_mounts_both_packs_read_only_in_an_isolated_container(part):
    argv = pack.launch_argv(config(), Path("/campaign"), part)
    # Every program in the container is of this build, so all of them get the tested ROCr setting.
    variables = {f"{name}={value}" for name, value in pack.codec.ROCR_VARIABLES.items()}
    assert variables <= set(argv[: argv.index(config()["image"])])
    without = pack.launch_argv(config() | {"rocr_driver_memory": False}, Path("/campaign"), part)
    assert not variables & set(without)
    text = " ".join(argv)
    assert "--network none" in text and "/unused" not in text
    for inside in (pack.BASELINE, pack.CANDIDATE):
        assert sum(item.endswith(f"dst={inside},readonly") for item in argv) == 1
    assert argv[-1] == f"--only={part}" and argv[-2] == str(60 * pack.minutes(part)[1])
    assert f"dst={pack.BUILD}," in text
    assert "deepseek_pack_gate.py --worker" in text
    # Recorded prompts reach only the parts that replay them.
    assert ("/contexts" in text) == (part in ("turns", "leaks", "replies"))


def test_every_step_has_a_runner_and_both_arms_see_the_same_seeds(monkeypatch):
    for part, steps in pack.STEPS.items():
        for name in steps:
            assert name in pack.RUN or name.split("-")[0] in pack.KINDS, (part, name)
    contexts = [{"key": key, "index": i} for i, key in enumerate(("ctxa", "panel0", "ctxb"))]
    monkeypatch.setattr(pack.Path, "read_text", lambda _: json.dumps({"contexts": contexts}))
    plans = {}
    for part in ("turns", "leaks"):
        for name in pack.STEPS[part]:
            _, index, arm = name.split("-", 2)
            block = int(index) // len(pack.ARMS)
            plans.setdefault((part, arm), []).append(pack.reply_plan(part, block))
    for part in ("turns", "leaks"):
        old, new = (plans[part, arm] for arm in pack.ARMS)
        assert old == new
        rows = [row for block in old for row in block]
        assert len(rows) == len(set(rows))
    assert sum(map(len, plans["leaks", "new"])) == 48 + 8


def test_coding_is_a_stop_only_when_the_readout_fails_it():
    passed = "  packed     weighted KL 0.0435 \n  final      weighted KL 0.0410 \n"
    failed = "  final      weighted KL 0.0510 fails: code prose\n"
    prose = "  final      weighted KL 0.0510 fails: prose\n"
    absent = "verdict: none without coding scores\n"
    for text, expected in ((passed, False), (failed, True), (prose, False), (absent, None)):
        assert pack.coding_stop({"readout": text, "arm": "final"}) is expected
    # Both packs of a session are in one readout.
    both = {"readout": failed + "  backup     weighted KL 0.0430 \n"}
    assert pack.coding_stop(both | {"arm": "final"}) and not pack.coding_stop(
        both | {"arm": "backup"}
    )


def test_difference_interval():
    change, low, high = pack.difference(10, 100, 30, 100)
    assert change == pytest.approx(0.2)
    # Newcombe's hybrid score interval for 30/100 against 10/100.
    assert (low, high) == (pytest.approx(0.0912, abs=2e-3), pytest.approx(0.3040, abs=2e-3))
    assert pack.difference(0, 0, 1, 2) is None


def start(checkout, receipt, build="deepseek-1214-c4-v9"):
    """Run only the receipt reader of the start script."""
    text = (HERE / "start-deepseek-1214.sh").read_text()
    begin = text.index("read_pack_receipt() {")
    reader = text[begin : text.index("\n}\n", begin) + 3]
    path = checkout / "complete.json"
    path.write_text(json.dumps(receipt))
    script = (
        f'set -euo pipefail\nfail() {{ echo "$*" >&2; exit 1; }}\npack_receipt={path} pack=c4\n'
        f"engram_sha={'e' * 64} max_context=409600 build_subpath={build}\n{reader}\nread_pack_receipt\n"
    )
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)


def test_start_needs_a_complete_receipt_for_this_pack(tmp_path):
    for part in pack.REQUIRED:
        (tmp_path / f"{part}.json").write_text("{}")
    digests = {part: pack.gate.digest(tmp_path / f"{part}.json") for part in pack.REQUIRED}
    receipt = {
        "status": "complete",
        "pack": "c4",
        "engram_sha256": "e" * 64,
        "max_context": 409600,
        "artifact_sha256": "a" * 64,
        "release_sha256": "b" * 64,
        "image": "sha256:" + "c" * 64,
        "source_revision": "d" * 40,
        "expert_pair_split": "layer-balanced",
        "expert_primary_pins": "none",
        "coding_clearly_worse": False,
        "parts": digests,
    }
    result = start(tmp_path, receipt)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[:3] == ["b" * 64, "sha256:" + "c" * 64, "a" * 64]
    assert lines[5] == "false" and lines[7:11] == ["d" * 40, "layer-balanced", "none", "512"]
    assert lines[11:] == ["compiled", "", "default"]
    # Only the release that has the option starts with a counts file, and only with the tested one.
    file = tmp_path / "counts.txt"
    file.write_text("3:0 1\n")
    counts = {"path": str(file), "sha256": pack.gate.digest(file)}
    counted = receipt | {"placement_counts": counts}
    result = start(tmp_path, counted, "deepseek-1214-release-next")
    assert result.stdout.splitlines()[11:13] == [counts["sha256"], str(file)], result.stderr
    assert start(tmp_path, counted, "deepseek-1214-next-typed").returncode != 0
    changed = receipt | {"placement_counts": counts | {"sha256": "0" * 64}}
    assert start(tmp_path, changed, "deepseek-1214-release-next").returncode != 0
    assert (
        start(
            tmp_path, receipt | {"placement_counts": None}, "deepseek-1214-release-next"
        ).returncode
        == 0
    )
    # Only c4-v9 and c4-v9k have the smaller margin that a marked pack needs.
    marked = receipt | {"helper_margin_mib": 128}
    assert start(tmp_path, marked).stdout.splitlines()[10] == "128"
    assert start(tmp_path, marked, "deepseek-1214-c4-v9k").stdout.splitlines()[10] == "128"
    assert start(tmp_path, marked, "deepseek-1214-c4-v8").returncode != 0
    assert start(tmp_path, receipt, "deepseek-1214-c4-v8").returncode == 0
    assert start(tmp_path, receipt | {"helper_margin_mib": 64}).returncode != 0
    # Only anon-mailbox has a tested ROCr setting, and its receipt must name it.
    mailbox = "deepseek-1214-anon-mailbox"
    for setting, line in ((True, "driver"), (False, "default")):
        result = start(tmp_path, receipt | {"rocr_driver_memory": setting}, mailbox)
        assert result.stdout.splitlines()[13] == line, result.stderr
    for value in (None, 1, "on"):
        assert start(tmp_path, receipt | {"rocr_driver_memory": value}, mailbox).returncode != 0
    assert start(tmp_path, receipt, mailbox).returncode != 0
    assert start(tmp_path, receipt | {"rocr_driver_memory": True}).returncode != 0
    # An unknown or bad coding result needs the owner's --accept-gate-status.
    for value in (True, None):
        assert (
            start(tmp_path, receipt | {"coding_clearly_worse": value}).stdout.splitlines()[5]
            == "true"
        )
    for change in (
        {"pack": "other"},
        {"status": "running"},
        {"expert_primary_pins": None},
        {"expert_pair_split": "band"},
        {"max_context": 262144},
        {"engram_sha256": "f" * 64},
        {"parts": {}},
        {"parts": digests | {"correct": "0" * 64}},
        {"parts": {part: digests[part] for part in digests if part != "speed"}},
    ):
        assert start(tmp_path, receipt | change).returncode != 0, change
    # A named measured part may be missing for a reason, with --accept-gate-status; a blocking one never.
    for part in pack.REQUIRED:
        excused = {
            "parts": {name: digests[name] for name in digests if name != part},
            "missing_parts": [part],
        }
        assert start(tmp_path, receipt | excused).returncode != 0, part
        result = start(tmp_path, receipt | excused | {"missing_reason": "no time"})
        assert (result.returncode != 0) == (part in pack.BLOCKING), part
        if result.returncode == 0:
            assert result.stdout.splitlines()[5] == "true"


def test_finish_leaves_out_only_named_measured_parts(tmp_path, monkeypatch):
    published = {}
    monkeypatch.setattr(
        pack, "atomic_json", lambda path, value: published.update({path.name: value})
    )
    sealed = config() | {
        "expert_pair_split": "layer-balanced",
        "expert_primary_pins": "auto",
        "source_revision": "d" * 40,
        "release_sha256": "b" * 64,
        "artifact_sha256": "a" * 64,
        "engram_sha256": "e" * 64,
        "expert_list_sha256": "f" * 64,
        "inventory": "separate",
        "max_context": 409600,
    }
    for part in pack.REQUIRED:
        if part not in ("coding", "starts"):
            (tmp_path / f"{part}.json").write_text("{}")
    startup = {"steps": {"c16": {"placement_digest": "0"}}}
    (tmp_path / "startup.json").write_text(json.dumps(startup))
    gap = "unfinished: program"
    monkeypatch.setattr(pack, "codec_gate_missing", lambda _: gap)
    pack.finish(tmp_path, sealed, ["coding", "starts"], "no time")
    gap = None
    monkeypatch.setattr(pack, "BUILD_CHECKS", {"tiers": tmp_path / "tiers-check.json"})
    monkeypatch.setattr(pack, "OPTIONAL_CHECKS", {"load": tmp_path / "load-check.json"})
    # A check that is missing, failed, without a server or of an earlier server gives no receipt.
    server = pack.gate.SERVER
    for check in (
        None,
        {"binaries": {server: "0" * 64}, "rocr_driver_memory": True},
        # The same server with the other ROCr setting, or before the setting was recorded.
        {"binaries": {server: "b" * 64}, "rocr_driver_memory": False},
        {"binaries": {server: "b" * 64}},
        {"status": "fail", "server_sha256": "b" * 64, "rocr_driver_memory": True},
        {"status": "pass", "rocr_driver_memory": True},
        {"status": "pass", "server_sha256": "0" * 64, "rocr_driver_memory": True},
        {"status": "pass", "server_sha256": "b" * 64, "rocr_driver_memory": False},
    ):
        if check:
            pack.BUILD_CHECKS["tiers"].write_text(json.dumps(check))
        pack.finish(tmp_path, sealed, ["coding", "starts"], "no time")
    assert not published
    for setting in (None, True):
        value = {"binaries": {server: "b" * 64}, "rocr_driver_memory": setting}
        pack.BUILD_CHECKS["tiers"].write_text(json.dumps(value))
        assert pack.checks_missing(sealed, pack.BUILD_CHECKS) == []
    pack.finish(tmp_path, sealed)
    pack.finish(tmp_path, sealed, ["coding"], "no time")
    assert not published
    for without, reason in ((["coding", "starts"], None), (["server", "coding", "starts"], "x")):
        with pytest.raises(RuntimeError):
            pack.finish(tmp_path, sealed, without, reason)
    pack.finish(tmp_path, sealed, ["coding", "starts"], "no time")
    receipt = published["complete.json"]
    assert receipt["missing_parts"] == ["coding", "starts"]
    assert receipt["missing_reason"] == "no time" and receipt["coding_clearly_worse"] is None
    assert receipt["optional_checks_missing"] == ["load"] and list(receipt["build_checks"]) == [
        "tiers"
    ]


def test_nothing_runs_before_the_pack_is_correct(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(pack, "take_earlier", lambda *_: None)
    monkeypatch.setattr(pack, "take_shared", lambda *_: None)
    monkeypatch.setattr(pack, "run_part", lambda _root, _config, part, *_: ran.append(part))
    for part in ("startup", "longctx", "server", "speed", "turns"):
        assert "needs a pass of `correct`" in pack.attempt(tmp_path, {"pack": "p"}, part, None)
    assert not ran
    (tmp_path / "correct.json").write_text("{}")
    assert pack.attempt(tmp_path, {"pack": "p"}, "startup", None) is None and ran == ["startup"]


def test_the_message_check_counts_only_for_the_server_that_is_built(tmp_path, monkeypatch):
    receipt, built = tmp_path / "result.json", "b" * 64
    setting = pack.codec.ROCR_DRIVER_MEMORY
    monkeypatch.setattr(messages.gate, "run", lambda *_: f"{built}  server\n")
    assert not messages.passed(receipt)
    for value, expected in (
        ({"status": "pass"}, False),
        ({"status": "fail", "server_sha256": built}, False),
        ({"status": "pass", "server_sha256": "a" * 64}, False),
        ({"status": "pass", "server_sha256": built}, False),
        ({"status": "pass", "server_sha256": built, "rocr_driver_memory": not setting}, False),
        ({"status": "pass", "server_sha256": built, "rocr_driver_memory": setting}, True),
    ):
        receipt.write_text(json.dumps(value))
        assert messages.passed(receipt) is expected


def test_until_never_starts_a_part_that_would_end_later(tmp_path, capsys):
    now = datetime(2026, 12, 23, 7, 0).astimezone()
    limit = now.timestamp() + 60 * pack.minutes("speed")[0]
    assert pack.fits(tmp_path, {}, "speed", limit, now)
    assert not pack.fits(tmp_path, {}, "speed", limit - 60, now)
    assert "speed: would end about 07:39" in capsys.readouterr().out
    # Finished steps are not run again.
    (tmp_path / "step-pair-0.json").write_text("{}")
    assert pack.fits(tmp_path, {}, "speed", limit - 60, now)


def test_until_is_the_next_such_time(capsys):
    evening = datetime(2026, 12, 22, 17, 30).astimezone()
    until = datetime.fromtimestamp(pack.parse_until("08:50", evening)).astimezone()
    assert until == datetime(2026, 12, 23, 8, 50).astimezone()
    assert "08:50 is Wednesday 2026-12-23 08:50" in capsys.readouterr().out
    with pytest.raises(ValueError, match="already passed"):
        pack.parse_until("2026-12-22 08:50", evening)


def test_the_extra_speed_pairs_run_together():
    argv = [sys.executable, "-B", "deepseek_pack_gate.py", "--pack", "c4", "--dry-run"]
    argv += ["--only", "speed-2"]
    result = subprocess.run(argv, cwd=HERE, capture_output=True, text=True, check=False)
    assert result.returncode == 2 and "run together" in result.stderr


def test_stopping_the_runner_ends_the_scoring_workers(tmp_path):
    lock, ready = tmp_path / "gpu.lock", tmp_path / "ready"
    # The worker is a grandchild that holds the lock, as under c4x/run.sh.
    # timeout moves it to another process group, as in news-score/gpu-inner.sh.
    inner = f"touch {ready}; sleep 60 & wait"
    script = f"flock {lock} timeout 60 bash -c '{inner}' & wait"
    code = (
        "import signal, sys\nimport deepseek_pack_gate as pack\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))\n"
        "pack.run_group(['bash', '-c', sys.argv[1]])\n"
    )
    with subprocess.Popen([sys.executable, "-B", "-c", code, script], cwd=HERE) as runner:
        deadline = time.monotonic() + 20
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert subprocess.run(["flock", "-n", lock, "true"], check=False).returncode == 1
        runner.terminate()
        assert runner.wait(timeout=20) == 143
    assert subprocess.run(["flock", "-n", lock, "true"], check=False).returncode == 0


def test_a_backup_pack_takes_over_only_finished_work_of_the_same_session(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "RUNS", tmp_path)
    session = config() | dict.fromkeys(pack.SESSION, "same")
    backup = session | {"pack": "a", "shared": "b"}
    first, own = tmp_path / "b", tmp_path / "a"
    first.mkdir()
    own.mkdir()
    pack.take_shared(own, backup, "server")  # The first pack was never sealed.
    (first / "plan.json").write_text(json.dumps(session | {"pack": "b"}))
    legs = [name for name in pack.STEPS["turns"] if name.endswith("-03u4n")]
    (first / f"step-{legs[0]}.json").write_text('{"result": {}}')
    (first / "server.json").write_text('{"status": "pass"}')
    (first / "correct.json").write_text('{"status": "pass"}')
    (first / "coding.json").write_text('{"readout": "text", "arm": "final", "backup": "a"}')
    (first / "starts.json").write_text('{"readout": "text", "arm": "final"}')
    for part in pack.PARTS:
        pack.take_shared(own, backup, part)
    # Not the pack's own blocking parts, a run that did not score it, or half of the replies.
    assert sorted(path.name for path in own.iterdir()) == ["coding.json", "server.json"]
    assert json.loads((own / "coding.json").read_text())["arm"] == "backup"
    assert pack.arm_replies(own, backup, "turns", "03u4n").parts[-3:] == ("a", "turns", "03u4n")
    for name in legs:
        (first / f"step-{name}.json").write_text('{"result": {}}')
    before = pack.minutes_left(own, backup, "turns")
    pack.take_shared(own, backup, "turns")
    assert pack.minutes_left(own, backup, "turns") == before - 32
    assert pack.arm_replies(own, backup, "turns", "03u4n").parts[-3:] == ("b", "turns", "03u4n")
    assert pack.arm_replies(own, backup, "turns", "new").parts[-3:] == ("a", "turns", "new")
    (first / "plan.json").write_text(json.dumps(session | {"pack": "b", "image": "other"}))
    with pytest.raises(RuntimeError, match="another session"):
        pack.take_shared(own, backup, "leaks")


def test_a_campaign_on_the_earlier_build_is_taken_over_where_it_holds(tmp_path, monkeypatch):
    runs, earlier, codec_root = (tmp_path / name for name in ("runs", "earlier", "codec"))
    earlier_codec = tmp_path / "earlier-codec"
    for name, value in {
        "RUNS": runs,
        "EARLIER_RUNS": earlier,
        "REPLIES": tmp_path / "replies",
        "EARLIER_REPLIES": tmp_path / "earlier-replies",
        "CODEC_ROOT": codec_root,
    }.items():
        monkeypatch.setattr(pack, name, value)
    monkeypatch.setattr(pack.codec, "results_root", lambda _: earlier_codec)
    split = {"old": False, "new": False}
    monkeypatch.setattr(pack, "splits_at_the_last_message", split.get)
    argv = config()["argv"]
    prompts = argv["new"].index("--kv-ram-system-prompts") + 1
    plan = dict.fromkeys(pack.EARLIER_SAME, "x") | {
        "pack": "a",
        "argv": argv,
        "source_revision": "new",
    }
    plan["gate_sha256"] = pack.gate_sources()
    other = plan | {
        "source_revision": "old",
        "argv": {
            arm: ["/build/old", *words[1:prompts], "16", *words[prompts + 1 :]]
            for arm, words in argv.items()
        },
    }
    # The scripts of the earlier build's gate that name a build.
    ported = dict.fromkeys(pack.PORTED_SCRIPTS, "old")
    assert ported.keys() <= plan["gate_sha256"].keys()
    other["gate_sha256"] = plan["gate_sha256"] | ported
    root, done = runs / "a", earlier / "a"
    for path in (root, done, codec_root, earlier_codec):
        path.mkdir(parents=True)

    def take(*parts):
        for part in parts:
            pack.take_earlier(root, plan, part)
        return sorted(path.name for path in root.iterdir())

    def passed(place):
        (place / "program.json").write_text("{}")
        (place / "program-logits.json").write_text('{"passed": true}')

    assert take(*pack.PARTS) == []  # No campaign on the earlier build.
    for part in pack.PARTS:
        (done / f"{part}.json").write_text('{"status": "pass", "arm": "final", "backup": "b"}')
    for changed in (
        {"image": "y"},
        {"argv": argv | {"new": [*argv["new"], "--more"]}},
        {"gate_sha256": other["gate_sha256"] | {"deepseek_main_gate.py": "changed"}},
    ):
        (done / "plan.json").write_text(json.dumps(other | changed))
        assert take(*pack.PARTS) == []
    (done / "plan.json").write_text(json.dumps(other))
    scores = ["coding.json", "starts.json"]
    counts = pack.counts_option({"sha256": "c"})
    placed = plan | {"argv": argv | {"new": [*argv["new"], *counts]}}
    assert pack.earlier_campaign(placed, "coding") == done
    assert pack.earlier_campaign(placed, "turns") is None
    # The earlier build must have shown that its logits are the base build's, and so must this one.
    assert take(*pack.PARTS) == scores
    value = json.loads((root / "coding.json").read_text())
    assert value["arm"] == "final" and value["from_build"] == pack.EARLIER_BUILD
    assert "backup" not in value
    passed(earlier_codec)
    split["new"] = True  # Other replies, although `program` may be identical.
    assert take(*pack.PARTS) == scores
    split["new"] = False
    with pytest.raises(RuntimeError, match="program first"):
        take("turns")
    passed(codec_root)
    (root / f"step-{next(iter(pack.STEPS['leaks']))}.json").write_text("{}")  # Already begun here.
    assert set(take(*pack.PARTS)) - set(scores) == {
        "turns.json",
        "replies.json",
        f"step-{next(iter(pack.STEPS['leaks']))}.json",
    }
    # The replies stay where they were drawn, 03u4n's perhaps in the campaign of the first pack.
    assert pack.arm_replies(root, plan, "turns", "new") == tmp_path / "earlier-replies/a/turns/new"
    assert pack.arm_replies(root, plan, "leaks", "new") == tmp_path / "replies/a/leaks/new"
    (done / "plan.json").write_text(json.dumps(other | {"shared": "b"}))
    (done / "shared-replies.json").write_text("{}")
    assert pack.arm_replies(root, plan, "holdout", "03u4n") == (
        tmp_path / "earlier-replies/b/holdout/03u4n"
    )


def test_only_the_sealed_and_tested_programs_are_qualified(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "CODEC_ROOT", tmp_path)
    sealed, tested = {"a": "1", "b": "2"}, []
    setting = pack.codec.ROCR_DRIVER_MEMORY
    now = SimpleNamespace(text="1 /a\n2 /b")
    monkeypatch.setattr(pack.gate, "run", lambda *_, **__: now.text)
    monkeypatch.setattr(pack.codec, "require_helper_check", tested.append)
    with pytest.raises(RuntimeError, match="seal the codec gate first"):
        pack.tested_build()
    plan = {"rocr_driver_memory": not setting, "binaries": {"codec": sealed}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(RuntimeError, match="the other ROCr setting"):
        pack.tested_build()
    plan["rocr_driver_memory"] = setting
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(RuntimeError, match="no race check"):
        pack.tested_build()
    (tmp_path / "racecheck.json").write_text("{}")
    pack.tested_build()
    assert len(tested) == 1
    now.text = "1 /a\n3 /b"
    with pytest.raises(RuntimeError, match="changed after"):
        pack.tested_build()


def test_packs_are_compared_on_the_same_draws(tmp_path, monkeypatch):
    middle, low, high = pack.paired_difference([1, 1, 0, 0] * 25, [1, 1, 0, 1] * 25)
    assert middle == pytest.approx(25 / 102) and 0.15 < low < middle < high < 0.34
    middle, low, high = pack.paired_difference([0] * 100, [0] * 100)
    assert middle == 0 and low == pytest.approx(-high) and 0.01 < high < 0.03
    cells = [cell.name for cell in pack.balance.CELLS]

    def side(name, speed, loops):
        root = tmp_path / name
        root.mkdir()
        for pair in range(4):
            result = {
                arm: {"cells": {c: {"full_width_tok_s": rate * (1 + pair / 50)} for c in cells}}
                for arm, rate in (("03u4n", 100), ("new", speed + pair / 10))
            }
            (root / f"step-pair-{pair}.json").write_text(json.dumps({"result": result}))
        rows = [{"context": "r1", "seed": s, "label": "tool", "loop": s < loops} for s in range(20)]
        return (root, {"pack": name, "rows": rows})

    fields = {"tool_calls_valid": True, "action": "tool", "broken_call": None, "spike": False,
              "stop_cause": "eos", "finish": "stop"}  # fmt: skip
    monkeypatch.setattr(
        pack,
        "score_replies",
        lambda _, config: {
            f"{kind}/new": [r | fields for r in config["rows"]] for kind in pack.FIRST_SEED
        },
    )
    text = "\n".join(pack.compare_packs(side("a", 95, 4), side("b", 90, 1)))
    assert "b against a" in text and "C12 speed" in text and "-5.3%" in text
    assert "turns, loop: 4 and 1 of 20, -13.6 [" in text


def test_intervals_treat_a_context_as_one_cluster():
    # Ten replies in each of four contexts; only one context changes.
    old = [(context, 0) for context in "abcd" for _ in range(10)]
    new = [(context, context == "a") for context, _ in old]
    single = pack.difference(0, 40, 10, 40)
    middle, low, high = pack.widen_by_context(single, old, new)
    assert single[1] > 0 and low < 0 < middle == single[0] and high > single[2]
    # Contexts that all agree must not shrink the interval to a point.
    assert pack.widen_by_context((0.0, -0.1, 0.1), old, old) == (0.0, -0.1, 0.1)
    assert pack.widen_by_context(single, old[:10], new[:10]) == single


def test_report_before_the_partner_has_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pack, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(pack, "PRIVATE", tmp_path / "private")
    monkeypatch.setattr(pack, "CODEC_ROOT", tmp_path / "codec")
    monkeypatch.setattr(pack, "score_replies", lambda *_: pytest.fail("no replies to score"))
    for name in ("a", "b"):
        (pack.RUNS / name).mkdir(parents=True)
        (pack.RUNS / name / "plan.json").write_text("{}")
    settings = {"expert_pair_split": "layer-balanced", "expert_primary_pins": "auto"}
    first = config() | settings | {"pack": "b", "backup": {"pack": "a"}}
    pack.report(pack.RUNS / "b", first)
    assert "against" not in capsys.readouterr().out


def test_busy_legs_are_named():
    load = {}
    with pack.host_load(load, period=0.05):
        time.sleep(0.2)
    assert 0 <= load["host_busy_cpus"]["mean"] <= load["host_busy_cpus"]["peak"] + 32

    def pair(old, new):
        return {
            arm: {"host_busy_cpus": {"mean": mean, "peak": mean + 2}}
            for arm, mean in (("03u4n", old), ("new", new))
        }

    lines = pack.busy_legs({0: pair(5.0, 5.4), 1: pair(5.2, 14.0), 2: pair(4.9, 5.1)})
    assert [line for line in lines if "BUSY" in line] == [
        "  BUSY HOST: pair 1, new: 14.0 CPUs, at most 16.0; read this pair with care"
    ]
    assert pack.busy_legs({0: {"03u4n": {}, "new": {}}}) == []


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute).astimezone()


@pytest.fixture
def host(tmp_path, monkeypatch):
    """An evening of both packs on a simulated clock: each part takes its estimate."""
    settings = {"release_sha256": "r", "helper_margin_mib": 512, "rocr_driver_memory": True}
    sides = [(tmp_path / name, {"pack": name} | settings) for name in ("b", "a")]
    for root, _ in sides:
        root.mkdir()
    state = SimpleNamespace(sides=sides, order=[], broken={}, now=at(22, 17, 30).timestamp())
    state.at_time = []
    monkeypatch.setattr(pack, "PLAY", tmp_path / "play.json")
    monkeypatch.setattr(pack, "CODEC_ROOT", tmp_path)
    monkeypatch.setattr(pack, "FAILED", tmp_path / "evening-FAILED")
    plan = {"rocr_driver_memory": True, "binaries": {"codec": {pack.gate.SERVER: "r"}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(state.now, tz)

    def advance(seconds):
        state.now += seconds
        while state.at_time and state.at_time[0][0] <= state.now:
            state.at_time.pop(0)[1]()

    def run(root, name, part, minutes):
        if part in state.broken:
            advance(60)
            raise RuntimeError(state.broken[part])
        state.order.append((name, part, state.now, state.now + 60 * minutes))
        advance(60 * minutes)
        (root / f"{part}.json").write_text("{}")

    def run_part(root, config, part, until, may_start):
        may_start()
        if pack.fits(root, config, part, until):
            run(root, config["pack"], part, pack.minutes_left(root, config, part))

    def codec_gate(argv, **_):
        if argv[-1] in state.broken:
            return contextlib.nullcontext(SimpleNamespace(wait=lambda: 1))
        run(tmp_path, "codec", argv[-1], pack.CODEC_MINUTES[argv[-1]])
        if argv[-1] == "program":
            (tmp_path / "program-logits.json").write_text('{"passed": true}')
        child = SimpleNamespace(wait=lambda: 0)
        return contextlib.nullcontext(child)

    monkeypatch.setattr(pack, "datetime", Clock)
    monkeypatch.setattr(pack, "time", SimpleNamespace(
        time=lambda: state.now, sleep=advance, ctime=lambda: "now"))  # fmt: skip
    monkeypatch.setattr(pack, "run_part", run_part)
    monkeypatch.setattr(pack.subprocess, "Popen", codec_gate)
    monkeypatch.setattr(pack.gate, "locks_free", lambda: True)
    monkeypatch.setattr(pack, "open_campaign", lambda *_: contextlib.nullcontext())
    monkeypatch.setattr(pack, "take_shared", lambda *_: None)
    monkeypatch.setattr(pack, "finish", lambda *_: None)
    until = at(23, 8, 50).timestamp()
    state.run = lambda **options: pack.evening(sides, until, "19:00", "04:30", **options)
    state.timed = lambda: [
        row for row in state.order if row[1] in (*pack.TIMED, "served")
    ]  # fmt: skip
    return state


def test_replies_of_another_build_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "REPLIES", tmp_path)
    plan = dict.fromkeys(pack.REPLY_SOURCE, "x") | {"pack": "b"}
    pack.claim_replies(plan)
    pack.claim_replies(plan | {"max_context": 1})  # The same source: a repeated command goes on.
    for key in ("release_sha256", "artifact_sha256"):
        with pytest.raises(RuntimeError, match="another build or pack"):
            pack.claim_replies(plan | {key: "y"})
    pack.claim_replies(plan | {"pack": "a", "release_sha256": "y"})
    # Replies without a record are of unknown origin.
    (tmp_path / "c/turns").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="another build or pack"):
        pack.claim_replies(plan | {"pack": "c"})


def test_correct_is_published_only_after_the_logits_pass(tmp_path, monkeypatch):
    numpy = pytest.importorskip("numpy")
    vocab, rows, random = 64, len(pack.cand.p5_rows()), numpy.random.default_rng(0)
    monkeypatch.setattr(pack.codec, "VOCAB", vocab)
    monkeypatch.setattr(pack.gate, "locks_free", lambda: pytest.fail("the GPU runs are done"))
    truth = random.normal(size=(rows, vocab))

    def write(name, scale):
        (tmp_path / name).mkdir(exist_ok=True)
        logits = truth + scale * random.normal(size=truth.shape)
        logits.astype("<f4").tofile(tmp_path / name / "logits.bin")
        step = {"result": {"directory": name}}
        (tmp_path / f"step-{name}.json").write_text(json.dumps(step))

    def host(argv, **_):
        assert argv[0] == pack.codec.NUMPY_PYTHON
        assert argv[-3:] == ["--judge", "--pack", tmp_path.name]
        try:
            pack.judge(tmp_path)
        except RuntimeError:
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pack.subprocess, "run", host)
    (tmp_path / pack.CORRECT_RUNS).write_text('{"status": "pass"}')
    for name in pack.P5_RUNS:
        write(name, 0.2)
    write("p5-swapped", 1.0)
    with pytest.raises(RuntimeError, match="comparison of the logits failed"):
        pack.run_part(tmp_path, {}, "correct", None, lambda: None)
    assert not (tmp_path / "correct.json").exists()
    assert json.loads((tmp_path / "correct-logits.json").read_text())["failures"]
    write("p5-swapped", 0.2)
    pack.run_part(tmp_path, {}, "correct", None, lambda: None)
    assert json.loads((tmp_path / "correct.json").read_text())["logits"]["failures"] == []
    # A shortened file is no pass.
    (tmp_path / "correct.json").rename(tmp_path / "old.json")
    (tmp_path / "p5-third/logits.bin").write_bytes(b"")
    with pytest.raises(RuntimeError, match="comparison of the logits failed"):
        pack.run_part(tmp_path, {}, "correct", None, lambda: None)


@pytest.mark.parametrize("served", pack.cand.P5_SPLITS)
def test_the_third_placement_is_the_other_split(served, monkeypatch):
    monkeypatch.setattr(pack, "p5", lambda _directory, _config, placement: placement)
    settings = {"expert_pair_split": served}
    placements = {pack.p5_served(None, settings, None), pack.p5_third(None, settings, None)}
    assert placements == set(pack.cand.P5_SPLITS.values())


def test_a_part_waits_for_the_cards_before_it_needs_memory(tmp_path, monkeypatch):
    # Another run holds the cards and the memory: before the part starts, and again after the wait for a build.
    busy, started = [2], []

    def locks_free():
        busy[0] -= busy[0] > 0
        return busy[0] == 0

    def check_memory():
        if busy[0]:
            raise RuntimeError("host MemAvailable is below 30 GiB")

    @contextlib.contextmanager
    def timed_run(_parts):
        if not started:
            busy[0] = 3
        started.append("build lock")
        yield

    def launch(*_):
        (tmp_path / "speed.json").write_text("{}")
        return contextlib.nullcontext(SimpleNamespace(wait=lambda: 0))

    monkeypatch.setattr(pack.gate, "locks_free", locks_free)
    monkeypatch.setattr(pack.gate, "check_memory", check_memory)
    monkeypatch.setattr(pack.gate, "check_production", lambda: None)
    monkeypatch.setattr(pack.cand, "timed_run", timed_run)
    monkeypatch.setattr(pack, "fits", lambda *_: True)
    monkeypatch.setattr(pack, "launch_argv", lambda *_: [])
    monkeypatch.setattr(pack, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(pack.subprocess, "Popen", launch)
    pack.run_part(tmp_path, {}, "speed", None, lambda: None)
    assert started == ["build lock", "build lock"]


def test_an_evening_without_an_end_of_play_times_nothing_during_it(host, monkeypatch):
    host.run()
    names = [row[:2] for row in host.order]
    # Six speed pairs end before 19:00; then everything that is not timed goes on.
    assert names[:7] == [
        *(("b", part) for part in ("correct", "speed", "speed-2", "startup", "longctx", "server")),
        ("codec", "primary"),
    ]
    assert all(end <= at(22, 19).timestamp() or start >= at(23, 4, 30).timestamp()
               for *_, start, end in host.timed())  # fmt: skip
    # Every part of both packs and of the codec gate ran once.
    assert sorted(names) == sorted(
        [(name, part) for name in "ab" for part in pack.PARTS]
        + [("codec", part) for part in pack.CODEC_PARTS]
    )
    monkeypatch.setattr(pack.codec, "ROOT", host.sides[0][0])
    assert "racecheck" in pack.codec_gate_missing(host.sides[0][1])
    (pack.codec.ROOT / "racecheck.json").write_text("{}")
    assert pack.codec_gate_missing(host.sides[0][1]).startswith("unfinished: pairs, in ")
    (pack.codec.ROOT / "pairs.json").write_text("{}")
    assert pack.codec_gate_missing(host.sides[0][1]) is None


def test_play_over_and_play_on_move_the_timed_parts(host):
    def say(over, when):
        return when.timestamp(), lambda: pack.play_changes(over, None, when)

    host.at_time = [say(True, at(22, 22)), say(False, at(23, 1)), say(True, at(23, 3))]
    host.run()
    late = [start for *_, start, _ in host.timed() if start > at(22, 19).timestamp()]
    assert any(start < at(23, 1).timestamp() for start in late)
    assert not any(at(23, 1).timestamp() <= start < at(23, 3).timestamp() for start in late)


def test_an_evening_ends_when_correct_no_longer_fits(host):
    host.now = at(23, 8, 30).timestamp()
    host.run()
    assert {name for name, *_ in host.order} == {"codec"}  # Its short parts still fit.


def test_failures_end_the_output(host):
    host.broken = {"longctx": "stopped (1)"}
    with pytest.raises(RuntimeError) as error:
        host.run()
    assert str(error.value).splitlines()[1:] == [
        "FAILED b longctx: stopped (1)",
        "FAILED a longctx: stopped (1)",
    ]


def test_a_failed_codec_gate_ends_the_evening_unless_told_to_go_on(host):
    host.broken = {"program": "x"}
    with pytest.raises(RuntimeError, match="FAILED codec gate program"):
        host.run()
    assert host.order[-1][:2] == ("codec", "primary")
    assert "codec gate program: stopped (1)" in pack.FAILED.read_text()
    with pytest.raises(RuntimeError, match="FAILED codec gate program"):
        host.run(go_on=True)
    assert ("a", "starts") in [row[:2] for row in host.order]


def test_an_evening_needs_the_codec_gate_of_its_build(host):
    host.sides[0][1]["release_sha256"] = "other"
    with pytest.raises(RuntimeError, match="sealed for another build"):
        host.run()


def test_an_evening_of_a_marked_pack_needs_the_margin_part_first(host):
    host.sides[0][1]["helper_margin_mib"] = 128
    with pytest.raises(RuntimeError, match="b needs the codec gate's part margin"):
        host.run()
    assert host.order == []


def test_a_stopped_evening_ends_the_codec_gate_in_order(tmp_path, monkeypatch):
    class Child:
        code, calls = None, []

        def wait(self):
            if not self.calls:
                raise SystemExit(143)

        def terminate(self):
            self.calls.append("terminate")

    monkeypatch.setattr(pack, "CODEC_ROOT", tmp_path)
    monkeypatch.setattr(pack.gate, "locks_free", lambda: True)
    monkeypatch.setattr(pack.subprocess, "Popen", lambda *_: contextlib.nullcontext(Child()))
    with pytest.raises(SystemExit):
        pack.codec_part("served", None, lambda: None)
    assert Child.calls == ["terminate"]


def test_repeated_commands_keep_the_hours_of_play(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "PLAY", tmp_path / "play.json")
    seven = at(22, 19).timestamp()
    pack.plan_play("19:00", at(22, 17, 25))
    pack.plan_play("18:30", at(22, 17, 40))  # Before play, the last command counts.
    assert pack.play_intervals() == [[at(22, 18, 30).timestamp(), math.inf]]
    pack.plan_play("19:00", at(22, 17, 45))
    for now in (at(22, 23), at(23, 6), at(23, 7, 10)):  # The last one means Wednesday's 19:00.
        pack.plan_play("19:00", now)
        assert pack.play_intervals() == [[seven, math.inf]]
    pack.plan_play("18:30", at(22, 23))
    assert pack.play_intervals()[0][0] == at(22, 18, 30).timestamp()
    pack.play_changes(True, None, at(22, 23, 30))
    pack.plan_play("19:00", at(23, 1))
    assert len(pack.play_intervals()) == 1
    with pytest.raises(RuntimeError, match="nobody plays"):
        pack.play_changes(True, None, at(23, 1))
    pack.play_changes(False, None, at(23, 2))
    pack.play_changes(False, "01:50", at(23, 2, 5))
    assert pack.play_intervals()[1] == [at(23, 1, 50).timestamp(), math.inf]
    pack.play_changes(True, None, at(23, 3))
    pack.play_changes(False, "23:00", at(23, 3, 10))  # Both ends were wrong.
    assert pack.play_intervals() == [[at(22, 18, 30).timestamp(), math.inf]]


def test_pairs_during_play_are_reported_apart():
    pairs = {
        n: {arm: {"started": 10 * n, "ended": 10 * n + 9} for arm in pack.ARMS} for n in range(6)
    }
    assert pack.quiet_pairs(pairs, []) == pairs and pack.play_lines({}) == []
    assert sorted(pack.quiet_pairs(pairs, [[35, 41], [55, math.inf]])) == [0, 1, 2]
    assert pack.play_lines({4: pairs[4]})[0].startswith("  pairs 4 ran while people played")


def test_only_files_in_an_unknown_state_are_hashed_again(tmp_path, monkeypatch):
    paths = {name: tmp_path / name for name in ("03u4n", "new", "engram")}
    monkeypatch.setattr(pack, "BASELINE", paths["03u4n"])
    monkeypatch.setattr(pack, "CANDIDATE", paths["new"])
    files = {}
    for name, path in paths.items():
        path.write_text(name)
        files[name] = {
            "sha256": pack.gate.digest(path), "stamp": pack.codec.stamp(path), "hashed": name != "engram"
        }  # fmt: skip
    hashed, digest = [], pack.gate.digest
    monkeypatch.setattr(pack.gate, "digest", lambda path: hashed.append(path) or digest(path))
    sealed = {"engram": paths["engram"], "files": files}
    pack.check_files(sealed, tmp_path)
    assert hashed == [paths["engram"]]
    paths["new"].write_text("changed")
    with pytest.raises(RuntimeError, match="new changed after sealing"):
        pack.check_files(sealed, tmp_path)


def test_swapped_placement_keeps_the_pinned_records():
    names = ["mxfp4", "iq1_m", "iq2_xxs", "mxb3", "iq1_m", "iq1_m"]
    records = {str(i): {"new": [name, name]} for i, name in enumerate(names)}
    owners = [0, 0, 1, 2, 1, 2]
    assignment = {"source_ids": list(range(6)), "owners": owners}
    target = pack.swapped_map(
        assignment, {"layers": [{"records": records}]}, [1 << 26] * 3, ["mxfp4"]
    )
    assert target["source_ids"] == assignment["source_ids"]
    assert target["owners"][0] == 0 and target["owners"][1] != 0


def test_a_pack_runs_with_its_placement_counts_everywhere(tmp_path, monkeypatch):
    counts = {"path": "/private/counts.txt", "sha256": "c" * 64}
    value = f"{'c' * 64}:{pack.COUNTS}"
    served = pack.settings(SERVED, pack.CANDIDATE, "layer-balanced", "auto", 128, counts)
    assert served[-2:] == ["--expert-placement-counts", value]
    plan = config() | {"placement_counts": counts, "expert_pair_split": "layer-balanced"}
    assert f"type=bind,src=/private/counts.txt,dst={pack.COUNTS},readonly" in pack.launch_argv(
        plan, tmp_path, "startup"
    )
    assert not any(pack.COUNTS in item for item in pack.launch_argv(config(), tmp_path, "startup"))
    started = []

    @contextlib.contextmanager
    def workload(argv, _log, env=None):
        started.append((argv, env))
        yield SimpleNamespace(wait=lambda: 1, returncode=1)

    monkeypatch.setattr(pack.gate, "workload", workload)
    with pytest.raises(RuntimeError, match="P5 failed"):
        pack.run_p5(tmp_path, plan, "interleaved")
    with pytest.raises(RuntimeError, match="Engine test failed"):
        pack.engine()(tmp_path, plan, None)
    (p5, _), (_, env) = started
    assert p5[p5.index("--expert-placement-counts") + 1] == value
    assert env["NINFER_DEEPSEEK_V4_1_FLASH_PLACEMENT_COUNTS"] == value


def test_a_counts_file_names_every_expert_once():
    assert pack.counted_experts("# x\n\n0:3 7\n39:383 0\n") == {(0, 3), (39, 383)}
    with pytest.raises(RuntimeError, match="twice"):
        pack.counted_experts("0:3 7\n0:3 8\n")
