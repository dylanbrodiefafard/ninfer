"""Content and file identities shared by the max qualification launcher and workers."""

import hashlib
import json
import os
from contextlib import contextmanager

PACK_RESULT = "pack-result.json"
# Step 2 swap receipt of a swap pack, beside its superset.
SWAP_RECEIPT = "swap-receipt.json"
# Object name of the token embedding; a swap receipt's object hashes are keyed by object name.
EMBEDDING_NAME = "text/token_embedding"
# Step 2 record of the SHA-256 of a published pack's sealed instance, which a swap base needs.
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

    `raw` is a swap receipt; its verified output must be the instance `identity`. The swap field
    carries the base and the exact base seal and digest record bytes the swap admitted.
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


def artifact_identity(path):
    """Hash the whole packed file and reject changes to the snapshot being read."""
    with path.open("rb") as stream:
        snapshot = stamp(os.fstat(stream.fileno()))
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if stamp(os.fstat(stream.fileno())) != snapshot or file_stamp(path) != snapshot:
            raise RuntimeError("packed artifact changed while hashing")
    return dict(sha256=sha256, snapshot=snapshot)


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
        if stamp(os.fstat(fd)) != identity:
            raise RuntimeError("packed artifact changed while it was verified")


@contextmanager
def open_packed_snapshot(path, snapshot):
    """Open the hashed inode for a reference worker without rehashing its payload."""
    from tools.artifact.container import Artifact

    with path.open("rb") as stream:
        fd = stream.fileno()
        if stamp(os.fstat(fd)) != snapshot:
            raise RuntimeError("packed artifact changed before reference worker opened it")
        # Map the checked descriptor, not a second lookup of the campaign path.
        with Artifact.open(f"/proc/self/fd/{fd}") as artifact:
            yield artifact
        if stamp(os.fstat(fd)) != snapshot:
            raise RuntimeError("packed artifact changed during reference worker")
