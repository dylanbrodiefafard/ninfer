"""Content and file identities shared by the max qualification launcher and workers."""

import hashlib
import json
import os
import time
from contextlib import contextmanager

PACK_RESULT = "pack-result.json"
# Step 2 swap receipt of a swap pack, beside its superset.
SWAP_RECEIPT = "swap-receipt.json"
# Object name of the token embedding; a swap receipt's object hashes are keyed by object name.
EMBEDDING_NAME = "text/token_embedding"
# Step 2 content digest bound to the published verdict, which a swap base needs.
PACK_DIGEST = "pack-digest.json"
# Pack receipt importance kind of a sealed campaign; every other kind is an experiment.
SEALED_IMPORTANCE = "sealed"
# The c2 pack seal predates the importance and artifact-instance fields; c2 is never repacked,
# so its sealed record is checked in its original form.
UNBOUND_PACK_SEAL_CAMPAIGN = "max-max-1214-protected-02"


def swap_binding(raw, identity):
    """Return the pack seal's swap field and {freeze_sha256, imatrix_sha256} the swap packed.

    The second value names the freeze and imatrix snapshots the swap read; a seal of the swap
    must name the same ones.

    Compare the output identity recorded at publication, not the live artifact's stat. The swap
    field carries the base and the exact base seal and digest record bytes the swap admitted.
    """
    receipt = json.loads(raw)
    if receipt["kind"] != "sealed-adoption":
        raise RuntimeError("a sealed pack's swap must be a sealed adoption")
    if receipt["output_identity"] != identity:
        raise RuntimeError("swap receipt verified another instance")
    binding = dict(
        base_identity=receipt["base_identity"],
        base_sha256=receipt["base_sha256"],
        base_seal_sha256=receipt["inputs"]["base-seal.json"],
        base_digest_sha256=receipt["inputs"]["base-digest.json"],
        receipt_sha256=hashlib.sha256(raw).hexdigest(),
    )
    packed = dict(
        freeze_sha256=receipt["inputs"]["freeze/freeze.json"],
        imatrix_sha256=receipt["imatrix_sha256"],
    )
    return binding, packed


def stamp(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def file_stamp(path):
    return stamp(path.stat())


def pack_content(record):
    """Extract content identity from a current or legacy gate receipt."""
    size = record["size"] if "size" in record else record["snapshot"][2]
    return dict(size=size, sha256=record["sha256"])


def digest_content(raw, verdict_raw, sealed):
    """Validate the digest's binding to the exact published verdict bytes."""
    record = json.loads(raw)
    if record["verdict_sha256"] != hashlib.sha256(verdict_raw).hexdigest():
        raise RuntimeError("the base pack digest does not bind its published seal")
    prior = sealed.get("artifact")
    if "artifact" in record:  # Legacy pack-digest.json, whose artifact field was a stat key.
        if record["artifact"] != prior:
            raise RuntimeError("the base pack digest does not bind its published seal")
        record = dict(size=prior[2], sha256=record["sha256"], snapshot=prior)
    if isinstance(prior, list):
        if record["size"] != prior[2]:
            raise RuntimeError("the pack digest differs from its published size")
    elif not isinstance(prior, dict) or pack_content(record) != pack_content(prior):
        raise RuntimeError("the pack digest differs from its published content")
    return record


_verified = {}


def _identify(stream, expected):
    observed_ns = time.time_ns()
    snapshot = stamp(os.fstat(stream.fileno()))
    key = tuple(snapshot)
    # Linux filesystems can coalesce multiple writes into the same ctime tick. Only cache
    # a stat observed after that tick has certainly elapsed; no cache is needed for new files.
    cacheable = observed_ns - snapshot[4] >= 1_000_000_000
    sha256 = _verified.get(key) if cacheable else None
    if sha256 is None:
        if expected is not None and expected.get("cacheable") and snapshot == expected["snapshot"]:
            sha256 = expected["sha256"]
        else:
            stream.seek(0)
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = dict(size=snapshot[2], sha256=sha256, snapshot=snapshot)
    if cacheable:
        identity["cacheable"] = True
    if expected is not None and pack_content(identity) != pack_content(expected):
        raise RuntimeError("packed artifact content changed")
    if stamp(os.fstat(stream.fileno())) != snapshot:
        raise RuntimeError("packed artifact changed while hashing")
    if cacheable:
        _verified[key] = sha256
    return identity


def artifact_identity(path):
    """Hash a stable file, or reuse a hash verified under the same stat cache key."""
    return require_artifact(path, None)


def require_artifact(path, expected):
    """Verify the path's content and return its identity with a refreshed cache key."""
    with path.open("rb") as stream:
        identity = _identify(stream, expected)
        if file_stamp(path) != identity["snapshot"]:
            raise RuntimeError("packed artifact changed while hashing")
    return identity


@contextmanager
def open_verified(path):
    """Yield (artifact, identity) for one opened instance of `path`.

    The artifact maps the opened descriptor, and `identity` is that descriptor's stat identity,
    so a seal binds the instance that was verified, not a later lookup of the pathname. The
    identity must be unchanged when the block ends.
    """
    from tools.artifact.container import Artifact

    with path.open("rb") as stream:
        fd = stream.fileno()
        identity = stamp(os.fstat(fd))
        with Artifact.open(f"/proc/self/fd/{fd}") as artifact:
            yield artifact, identity
        if stamp(os.fstat(fd)) != identity or file_stamp(path) != identity:
            raise RuntimeError("packed artifact changed while it was verified")


@contextmanager
def verified_stream(path, expected):
    """Keep the verified descriptor open across a visit, then revalidate it and the path."""
    with path.open("rb") as stream:
        identity = _identify(stream, expected)
        yield stream
        _identify(stream, identity)
        require_artifact(path, identity)


@contextmanager
def open_packed_snapshot(path, expected):
    """Map the content-checked descriptor and verify it again after the worker finishes."""
    from tools.artifact.container import Artifact

    with (
        verified_stream(path, expected) as stream,
        Artifact.open(f"/proc/self/fd/{stream.fileno()}") as artifact,
    ):
        yield artifact
