"""CPU tests of pack.py on a tiny artifact. Run from the repository root with PYTHONPATH as in run.sh."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "out/tmp-vw"),
    str(Path(__file__).resolve().parent),
    str(ROOT / "tests/targets/deepseek_v4_1_flash"),
]

import pack  # noqa: E402
from test_mixed_decomp import _payload, _router, _write_w0  # noqa: E402

from tools.artifact.container import Artifact  # noqa: E402
from tools.convert.deepseek_v4_1_flash import profiles as p  # noqa: E402
from tools.convert.deepseek_v4_1_flash import typed_decomp as td  # noqa: E402


def test_pins_follow_the_codec_table():
    assert set(pack.pinned_codecs("auto")) <= {"mxfp4", "vq4b6"}
    assert pack.pinned_codecs("none") == ()


@pytest.mark.parametrize("inventory", ["separate", "shared"])
def test_verify_reads_every_plane_and_publishes_its_result(tmp_path, monkeypatch, inventory):
    monkeypatch.setattr(p, "HIDDEN", 256)
    monkeypatch.setattr(p, "INTERMEDIATE", 256)
    core = list(range(192))
    monkeypatch.setattr(p, "core_keep", lambda _: [core] * 2)
    base = tmp_path / "base.ninfer"
    _write_w0(base, core)
    selection = [
        dict.fromkeys(core, p.default_pair(0)) | {200: ("vq4b6", "mxb3"), 300: p.NATIVE_PAIR},
        dict.fromkeys(core, p.default_pair(1)) | {201: ("mxb3", "vq4b6")},
    ]
    marker = pack.INVENTORIES[inventory]

    def router(layer, ids, part, stride):
        data = b"".join(_router(layer, source, part) for source in ids)
        return data.ljust(len(data) // len(ids) * stride, b"\0")

    digests = [{str(s): {"new": list(pair)} for s, pair in layer.items()} for layer in selection]

    def planes(layer, pair, ids, part):
        for source in ids:
            data = _payload(layer, source, part, pair[td.PARTS.index(part)])
            digests[layer][str(source)][part] = {"sha256": pack.hashlib.sha256(data).hexdigest()}
            yield data

    artifact = tmp_path / "superset.ninfer"
    pace = pack.Pace(pack.Host(1e6, 0))
    with Artifact.open(base) as source:
        td.assemble(
            source, artifact, selection, marker, router_rows=router, planes=planes,
            copied=lambda raw: pace.pieces(raw, passes=2),
        )  # fmt: skip
    keep = {"kept_experts": {str(i): list(layer) for i, layer in enumerate(selection)}}
    (tmp_path / "keep.json").write_text(json.dumps(keep))
    receipt = {"list_sha256": "x", "layers": [{"records": layer} for layer in digests]}
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))

    # The decoder and the checkpoint are replaced; the stored bytes are read and compared.
    def plane(job):
        layer, source, part, codec, path, offset, digest = job
        with Path(path).open("rb") as stream:
            stream.seek(offset)
            data = stream.read(td.plane_bytes(codec, part))
        assert pack.hashlib.sha256(data).hexdigest() == digest, (layer, source, part)
        return [(matrix, 0.1, 0.2) for matrix in pack.PROJECTIONS[part]]

    monkeypatch.setattr(pack, "open_source", lambda *_: (None, {}, {}))
    monkeypatch.setattr(pack, "worker_pool", lambda *_: None)
    monkeypatch.setattr(pack, "AuditedSource", lambda *_: None)
    monkeypatch.setattr(pack, "check_source", lambda *_: None)
    monkeypatch.setattr(
        pack, "router_payload", lambda _, *row: pack.np.frombuffer(router(*row), pack.np.uint8)
    )
    monkeypatch.setattr(
        pack, "bounded", lambda _pool, _run, jobs, *_: ((i, plane(j)) for i, j in enumerate(jobs))
    )
    campaign = SimpleNamespace(
        args=SimpleNamespace(work=tmp_path, base=base, layers=None, threads=1),
        artifact=artifact, selection=selection, inventory=marker, pace=pace, host=None, list_sha256="x",
        stored=td.stored_records(selection, [core] * 2, marker), summary=lambda: None,
    )  # fmt: skip
    pack.verify(campaign)
    verified = json.loads((tmp_path / "verified.json").read_text())
    assert verified["sha256"] == pack.sha256(artifact)
    assert verified["planes"] == 2 * sum(map(len, campaign.stored))
    assert set(verified["worst_records"]) >= {"vq4b6/w1", "vq4b6/w2", "mxb3/w3"}

    digests[0]["200"]["down"]["sha256"] = "0" * 64
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(AssertionError):
        pack.verify(campaign)


def test_shared_planes_stay_in_the_file_of_the_pack_that_has_them(tmp_path):
    selection = {3: ("mxb3", "vq4b6"), 7: ("mxb3", "mxb3")}
    place = ("/early/layer-00.bin", 4096, "digest")
    planes, size = pack.layer_planes(
        selection, tmp_path / "own.bin", {(7, "gate_up", "mxb3"): place}
    )
    assert [7, "gate_up", "mxb3", *place] in planes and len(planes) == 4
    own = [plane for plane in planes if plane[-1] is None]
    ends = [plane[4] + td.plane_bytes(plane[2], plane[1]) for plane in own]
    # The planes to encode fill the pack's own file without gaps.
    assert sorted(plane[4] for plane in own) == [0, *sorted(ends)[:-1]] and max(ends) == size
    planes, _ = pack.layer_planes(selection, tmp_path / "own.bin", {}, {(3, "down", "vq4b6")})
    assert [plane[:3] for plane in planes] == [[3, "down", "vq4b6"]]


def test_direct_reads_return_any_range_and_refuse_a_short_one(tmp_path):
    path = tmp_path / "data"
    data = bytes(range(256)) * 50
    path.write_bytes(data)
    assert pack.read_direct(path, 4000, 5000) == data[4000:9000]
    assert pack.read_direct(path, 0, len(data)) == data
    with pytest.raises(OSError, match="short read"):
        pack.read_direct(path, 12000, 5000)


def spin():
    while True:
        pass


def cpu_ticks(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return fields[0], int(fields[11]) + int(fields[12])


def test_a_pause_stops_working_processes_at_once(tmp_path, monkeypatch):
    marker = tmp_path / "ENCODE-PAUSE"
    monkeypatch.setattr(pack, "PAUSE_FILES", (marker,))
    host = pack.Host(100, 0)
    host.watch()
    worker = pack.mp.get_context("fork").Process(target=spin, daemon=True)
    worker.start()
    waiting = pack.threading.Thread(target=host.wait)
    try:
        marker.touch()
        time.sleep(2)
        state, before = cpu_ticks(worker.pid)
        waiting.start()
        time.sleep(1)
        assert state == "T" and cpu_ticks(worker.pid) == ("T", before) and waiting.is_alive()
        marker.unlink()
        time.sleep(2)
        assert cpu_ticks(worker.pid)[1] > before and not waiting.is_alive()
        marker.touch()
        time.sleep(1)
    finally:
        host.close()
    assert cpu_ticks(worker.pid)[0] == "R"  # A closed pause leaves nothing stopped.
    worker.kill()
    worker.join()


def test_limits_follow_the_clock(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "PAUSE_FILES", ())
    monkeypatch.setattr(pack, "available_gib", lambda: 35)
    limits = tmp_path / "limits.json"
    limits.write_text('[["2026-01-01 00:00", 150, 30], ["2999-01-01 00:00", 100, 40]]')
    host = pack.Host(1, 0, limits)
    assert (host.megabytes, host.floor, host.reason) == (150, 30, None)
    limits.write_text('[["2026-01-01 00:00", 150, 30], ["2026-01-02 00:00", 100, 40]]')
    host.look()
    assert (host.megabytes, host.reason) == (100, "35 GiB available")
    for broken in ("[", "null", '[["2026-01-01 00:00", null, 30]]'):  # The last limits stay.
        limits.write_text(broken)
        host.look()
    assert host.megabytes == 100 and not host.free.is_set()


def test_common_planes_are_compared_one_by_one():
    first = {"mxfp4": ["0:5"], "codecs": {"0:3": ["vq4b6", "iq2_xs"], "1:3": ["mxb3", "mxb3"]}}
    second = {"mxfp4": ["0:5"], "codecs": {"0:3": ["vq4b6", "vq4b7"], "1:4": ["mxb3", "mxb3"]}}
    common = pack.list_planes(json.dumps(first)) & pack.list_planes(json.dumps(second))
    assert common == {(0, 5, part, "mxfp4") for part in td.PARTS} | {(0, 3, "gate_up", "vq4b6")}


@pytest.mark.parametrize("codec", ["vq4b6", "vq4b7"])
def test_shared_vq4_planes_need_the_same_encoder_and_feedback(tmp_path, codec):
    work = tmp_path / "early"
    (work / "planes").mkdir(parents=True)
    data = work / "planes/data.bin"
    data.write_bytes(b"x")
    fed = {"encoder.cpp": "sha", "factors": {"0": "f0", "1": "f1"}, "plain": ["0:7"]}
    unfed = {"encoder.cpp": "sha"}

    def shared(made, now, *planes):
        places = [[*plane, codec, "f", 0, "d"] for plane in planes]
        receipt = {
            "inputs": {"encoder": 1, codec: made},
            "file": data.name,
            "data": pack.file_identity(data.stat()),
            "planes": [*places, [3, "gate_up", "mxb3", "f", 9, "e"]],
        }
        (work / "planes/layer-00.json").write_text(json.dumps(receipt))
        campaign = SimpleNamespace(args=SimpleNamespace(share=[work]), proved={})
        return len(pack.Campaign.shared_planes(campaign, 0, {"encoder": 1} | now))

    down, gate_up, plain = (3, "down"), (3, "gate_up"), (7, "gate_up")
    assert shared(fed, {codec: fed}, down, gate_up, plain) == 4
    # Down planes and plain records do not depend on the factors, in either direction.
    assert shared(fed, {codec: unfed}, down, plain) == 3
    assert shared(unfed, {codec: fed}, down, plain) == 3
    # Another layer's factor does not matter; this layer's does.
    assert shared(fed, {codec: fed | {"factors": {"0": "f0", "1": "new"}}}, gate_up) == 2
    # A pack without the codec takes the others.
    assert shared(fed, {}, down, gate_up) == 1
    # Nothing is encoded again unnoticed.
    for now, plane in (
        (unfed, gate_up),
        (fed | {"factors": {"0": "new"}}, gate_up),
        (fed | {"plain": []}, plain),
        (fed | {"encoder.cpp": "new"}, down),
    ):
        with pytest.raises(ValueError, match="another encoder or feedback"):
            shared(fed, {codec: now}, plane)
    with pytest.raises(ValueError, match="other importance or encoder"):
        shared(fed, {"encoder": 2}, down)


def test_older_planes_are_used_only_in_codecs_with_the_same_bytes(tmp_path, monkeypatch):
    work = tmp_path / "early"
    (work / "planes").mkdir(parents=True)
    data = work / "planes/data.bin"
    data.write_bytes(b"x")
    fed = {"factors": {"0": "f"}, "plain": ["0:1"]}
    inputs = {
        "importance": "i",
        "encoder": {"code": "old", "ggml": "g"},
        "vq4b6": {"vq4_encoder.cpp": "old", **fed},
    }
    planes = [
        [expert, part, codec, "f", 0, f"{codec}{expert}"]
        for expert in range(9)
        for part in td.PARTS
        for codec in ("mxb3", "vq4b6")
    ]
    receipt = {"inputs": inputs, "file": data.name, "data": pack.file_identity(data.stat())}
    (work / "planes/layer-00.json").write_text(
        json.dumps(receipt | {"shared": {}, "planes": planes})
    )
    encoded, changed = [], []

    def digest(job):
        encoded.append(job)
        return "other" if job[3] in changed else job[3] + str(job[1])

    monkeypatch.setattr(pack, "plane_digest", digest)

    def prove(now):
        campaign = pack.Campaign.__new__(pack.Campaign)
        campaign.args = SimpleNamespace(share=[], share_older=[work])
        campaign.pace, campaign.proved = lambda _: None, {}
        encoded.clear()
        campaign.prove_older(SimpleNamespace(map=map), now)
        return campaign

    without = {"importance": "i", "encoder": {"code": "new", "ggml": "g"}}
    now = without | {"vq4b6": {"vq4_encoder.cpp": "new", **fed}}
    assert prove(now).proved == {work: {"mxb3", "vq4b6"}}
    # The plain record is encoded again beside records with feedback.
    vq4 = {source for _, source, part, codec in encoded if (part, codec) == ("gate_up", "vq4b6")}
    assert 1 in vq4 and len(vq4) == 1 + pack.OLDER_SAMPLES

    # One other plane rules MXB3 out, but stops a pack that would have to encode VQ4B6 again.
    changed.append("mxb3")
    found = prove(now).shared_planes(0, now)
    assert len(found) == 18 and {codec for *_, codec in found} == {"vq4b6"}
    changed[:] = ["vq4b6"]
    with pytest.raises(ValueError, match="to other bytes"):
        prove(now)
    # A pack without VQ4B6 does not look at those planes.
    assert prove(without).proved == {work: {"mxb3"}}
    assert {codec for *_, codec in encoded} == {"mxb3"}
    changed.clear()
    for other in (fed | {"factors": {"0": "g"}}, fed | {"plain": []}, {}):
        with pytest.raises(ValueError, match="has other feedback"):
            prove(without | {"vq4b6": {"vq4_encoder.cpp": "new"} | other})
    # Another layer's factor does not matter.
    other = {"factors": {"0": "f", "1": "new"}, "plain": ["0:1", "1:4"]}
    assert "vq4b6" in prove(without | {"vq4b6": {"vq4_encoder.cpp": "new"} | other}).proved[work]
    with pytest.raises(ValueError, match="other importance"):
        prove(now | {"importance": "j"})


def test_feedback_reaches_gate_and_up_of_the_records_that_are_not_plain(tmp_path, monkeypatch):
    vq4_plane = pack.vq4_plane
    monkeypatch.setattr(vq4_plane.td, "LAYERS", 2)
    monkeypatch.setattr(
        vq4_plane.vq4_encode,
        "encode",
        lambda *_, factor, **_options: None if factor is None else factor[0, 0],
    )
    rows = []
    for layer in range(2):
        path = tmp_path / f"L{layer:02d}.npy"
        pack.np.save(path, pack.np.full((4, 4), layer + 1, pack.np.float32))
        rows.append(f"{pack.sha256(path)}  {path.name}\n")
    (tmp_path / "SHA256SUMS").write_text("".join(rows))
    plain = tmp_path / "plain.json"
    plain.write_text('["01:7"]')

    def factor(*record, codec="vq4b6"):
        return vq4_plane.segments(None, *record, codec, None, None)

    try:
        assert factor(1, 3, "w1") is None  # Off by default.
        inputs = vq4_plane.use_factors(tmp_path, plain, [0, 1], pack.sha256)
        assert str(tmp_path) not in json.dumps(inputs) and inputs["plain"] == ["1:7"]
        assert [factor(0, 7, "w1"), factor(1, 3, "w3")] == [1, 2]
        assert factor(1, 3, "w2") is None and factor(1, 7, "w1") is None
        assert factor(1, 3, "w1", codec="vq4b7") == 2 and factor(1, 7, "w1", codec="vq4b7") is None
        assert vq4_plane.use_factors(tmp_path, None, [0], pack.sha256) != inputs
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="layer 1 differs"):
            vq4_plane.use_factors(tmp_path, None, [1], pack.sha256)
    finally:
        vq4_plane.FACTORS.clear()
        vq4_plane.PLAIN.clear()


def test_vq4b6_planes_are_counted_by_their_encoding():
    selection = [{3: ("vq4b6", "vq4b6"), 7: ("vq4b6", "mxb3")}, {3: ("mxb3", "vq4b6")}]
    fed = {"vq4b6": {"factors": {}, "plain": ["0:7"]}}
    assert pack.vq4_counts(selection, fed) == {
        "gate_up_feedback": 1, "gate_up_plain": 1, "down": 2,
    }  # fmt: skip
    assert pack.vq4_counts(selection, {"vq4b6": {}})["gate_up_plain"] == 2
    assert pack.has_feedback("0:3", fed) and not pack.has_feedback("0:7", fed)
    assert not pack.has_feedback("0:3", {"vq4b6": {}}) and not pack.has_feedback("0:3", {})
    assert not any(pack.vq4_counts([{3: ("mxb3", "iq1_m")}], {}).values())
    other = {"vq4b6": {}, "vq4b7": fed["vq4b6"]}
    assert pack.vq4_counts([{3: ("vq4b7", "mxb3"), 7: ("vq4b7", "vq4b6")}], other, "vq4b7") == {
        "gate_up_feedback": 1, "gate_up_plain": 1, "down": 0,
    }  # fmt: skip


def test_records_with_a_block_of_almost_no_importance_are_named():
    columns = pack.np.ones((2, 1024), pack.np.float32)
    columns[1, 256:512] = 1e-8
    importance = SimpleNamespace(columns=lambda *record: columns[record[-1] % 2])
    stored = [{2: ("vq4b6", "mxb3"), 3: ("vq4b6", "mxb3"), 5: ("mxb3", "vq4b6")}]
    assert pack.blank_records(importance, stored) == ["0:3"]
