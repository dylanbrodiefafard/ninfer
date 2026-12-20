"""Content and file identities shared by the max qualification launcher and workers."""

import hashlib
import os
from contextlib import contextmanager

PACK_RESULT = "pack-result.json"
# Pack receipt importance kind of a sealed campaign; every other kind is an experiment.
SEALED_IMPORTANCE = "sealed"
# The c2 pack seal predates the importance and artifact-instance fields; c2 is never repacked,
# so its sealed record is checked in its original form.
UNBOUND_PACK_SEAL_CAMPAIGN = "max-max-1214-protected-02"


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
