"""CPU tests of pack.py on a tiny artifact. Run from the repository root with PYTHONPATH as in run.sh."""

import json
import sys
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
    pace = pack.Pace(1e6)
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
        args=SimpleNamespace(work=tmp_path, base=base, layers=None, threads=1, ram_floor=0),
        artifact=artifact, selection=selection, inventory=marker, pace=pace, list_sha256="x",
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
