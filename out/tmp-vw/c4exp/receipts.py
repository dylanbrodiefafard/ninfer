"""Descriptor-bound inputs and generation-specific C4 replay results."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREES = HERE.parents[3]
ATTR = WORKTREES / "deepseek-1214-max-c2"
MEASURE = WORKTREES / "deepseek-1214-measure"
LLAMA = WORKTREES.parent / "tmp-1214/llama.cpp"
SOURCE_RECEIPT = Path(
    "/mnt/mediapool/jared_things/local_llm/deepseek-1214-packs/source-copy-v2.json"
)
SOURCE_SHA = "b9661b9ebb71e992ce0262fbbe1737e0636896b60fc0404310bba552b599bb68"
PACK_DIGESTS = {
    "max-max-1214-protected-03": "f123ea69fdecad6dce5b1cb9262f8506896eff08fd047791d35ec7107250c5f4",
    "max-max-1214-protected-03u4n": "19a07dcc6cedcf848796fd88f50f687cb2af20037851139531c24121fd0f59aa",
}
IQ_DIGESTS = {
    37: "28653365e1e8e4cb6c963113823101c250e9dd9933b4de006471f46b0871dc40",
    38: "b24df7cdf4c79548c6783de2588aba1317b48e047700debb4cb329b70ab4eebb",
}


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stamp(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def require_fd(stream, expected):
    require(stamp(os.fstat(stream.fileno())) == expected, "opened input differs from its seal")


def fd_path(stream):
    return Path(f"/proc/self/fd/{stream.fileno()}")


def snapshot(stream, *, content=False):
    """Hash the opened descriptor, optionally returning the exact bytes read."""
    before = stamp(os.fstat(stream.fileno()))
    stream.seek(0)
    data = stream.read() if content else None
    digest = sha(data) if content else hashlib.file_digest(stream, "sha256").hexdigest()
    require_fd(stream, before)
    return digest, data


def read(path, expected=None, *, parse=True):
    with path.open("rb") as stream:
        digest, data = snapshot(stream, content=True)
    require(expected is None or digest == expected, f"digest mismatch: {path.name}")
    return digest, json.loads(data) if parse else data


def pack(run, source=None):
    step2 = run / "step2"
    digest_sha, digest = read(step2 / "pack-digest.json", PACK_DIGESTS[run.name])
    _, verdict = read(step2 / "verdict", digest["verdict_sha256"])
    freeze_sha, freeze = read(run / "step1/freeze.json", verdict["freeze_sha256"])
    keep_sha, keep = read(run / "step1/keep.json")
    by_layer = keep["kept_experts"]
    ordered = [by_layer[str(i)] for i in range(len(by_layer))]
    require(ordered == freeze["ordered_keep"], "pack keep differs from frozen order")
    require(
        digest["artifact"] == verdict["artifact"]
        and verdict["status"] == "PASS"
        and verdict["supervised"] is True,
        "pack lacks supervised seal",
    )
    binding = {**digest, "pack_digest_sha256": digest_sha, "freeze": freeze_sha, "keep": keep_sha}
    swap = None
    if source is not None:
        swap_sha, swap = read(step2 / "swap-receipt.json", verdict["swap"]["receipt_sha256"])
        require(
            swap["output_identity"] == digest["artifact"]
            and swap["inputs"]["freeze/freeze.json"] == freeze_sha
            and swap["inputs"]["freeze/keep.json"] == keep_sha
            and swap["base_sha256"] == source["sha256"],
            "IQ donor swap does not derive from W0 and its frozen order",
        )
        binding["swap"] = swap_sha
    return binding, ordered, swap


def source_inputs(source, expected):
    digest, receipt = read(SOURCE_RECEIPT, expected)
    require(
        receipt["version"] == 2
        and receipt["identical"] is True
        and receipt["canonical"] == str(source),
        "invalid canonical checkpoint receipt",
    )
    entries = receipt["files"]
    metadata = ["model.safetensors.index.json", "tokenizer.json"]
    index = read(source / metadata[0], entries[metadata[0]]["sha256"])[1]["weight_map"]
    names = sorted(set(index.values()).union(metadata))
    selected = {name: entries[name] for name in names}
    for name, entry in selected.items():
        require(
            Path(name).name == name
            and entry["equal"] is True
            and stamp((source / name).stat()) == entry["canonical_stat"],
            f"source instance differs from the hashed receipt: {name}",
        )
    return {"receipt_sha256": digest, "files": selected}, index


def implementation():
    """Bind commits and actual imported sources, including the private analysis helper."""
    roots = (HERE, ATTR, MEASURE, LLAMA)
    commits = {
        str(root): subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True
        ).strip()
        for root in roots
    }
    # Include the local launch path and every project module used by the forward/report.
    files = {HERE / name for name in ("launch.sh", "supervise.py", "receipts.py", "replay.py")}
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name and Path(name).is_absolute():
            path = Path(name).resolve()
            if path.suffix == ".py" and any(path.is_relative_to(root) for root in roots):
                files.add(path)
    return {"commits": commits, "files": {str(p): read(p, parse=False)[0] for p in sorted(files)}}


def verify_implementation(binding):
    for path, digest in binding["files"].items():
        read(Path(path), digest, parse=False)


def publish(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(encode(value) + b"\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_result(directory, receipt):
    """Validate both raw and report on every resume, including a skip-only run."""
    raw, report = (directory / name for name in ("addback.json", "report.json"))
    if not raw.exists():
        require(not report.exists(), "report has no bound raw result")
        return None, None, False
    raw_sha, doc = read(raw)
    require(doc["receipt"] == receipt, "raw result receipt mismatch")
    rows = receipt["run"]["panel"]["rows"]
    require(list(doc["values"]) == [row["name"] for row in rows], "result row order mismatch")
    arms = ["null", *[arm[0] for arm in receipt["arms"]], "full", "noise"]
    require(doc["arms"] == arms, "result arm order mismatch")
    for row in rows:
        values = doc["values"][row["name"]]
        require(set(values) == {*arms, "base"}, "result arm inventory mismatch")
        require(
            all(len(v["terms"]) == len(row["probes"]) for v in values.values()),
            "result probe count mismatch",
        )
    if report.exists():
        _, result = read(report)
        require(
            result["receipt"] == receipt and result["raw_sha256"] == raw_sha,
            "report receipt mismatch",
        )
        require(set(result["metrics"]) == {"rows/tc", "rows/eos"}, "incomplete report")
        return raw_sha, doc, True
    return raw_sha, doc, False
