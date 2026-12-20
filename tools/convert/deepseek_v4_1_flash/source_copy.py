"""Prove a checkpoint copy byte-identical to the audited 1214 source, and read only through it.

`hash` streams every checkpoint file of both the canonical directory and the copy through an
open descriptor. Each descriptor's stat identity is taken before and after hashing, and a
change rejects the file. The receipt records, per file, both SHA-256 values, the
Hugging Face download etag of the copy when present (LFS SHA-256 for shards, git blob SHA-1 for
small files), each copy shard's safetensors header digest, and each side's stat identity
(device, inode, size, mtime and ctime in nanoseconds; the canonical form is the one the
calibration audit binds). Canonical hashing reads the full checkpoint once and is scheduled
outside GPU reference streaming.

`VerifiedSource` is the converter's only payload reader for a copy. It rechecks every receipt
file's stat identity on both sides when it opens, reads the shard index from bytes it hashes
against the receipt, brackets each shard open with stat checks and compares its safetensors
header digest. `close` rechecks every identity, so a copy that changed while the pack read it
fails the pack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from gguf.utility import LocalTensor, LocalTensorRange

from .pack_1214 import Source

# Download bookkeeping and interpreter caches are not checkpoint content.
IGNORED = frozenset((".cache", "__pycache__"))
INDEX = "model.safetensors.index.json"
VERSION = 2


def checkpoint_files(root):
    out = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if IGNORED.intersection(rel.parts) or not path.is_file():
            continue
        out[str(rel)] = path.stat().st_size
    return out


def identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def header(path):
    with path.open("rb") as stream:
        (n,) = struct.unpack("<Q", stream.read(8))
        return stream.read(n)


def hash_file(path):
    """Return (sha256, git blob sha1, stat identity) of one stable file instance."""
    fd = os.open(path, os.O_RDONLY)
    try:
        before = os.fstat(fd)
        sha, blob = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % before.st_size)
        while chunk := os.read(fd, 16 << 20):
            sha.update(chunk)
            blob.update(chunk)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    if identity(before) != identity(after) or identity(os.stat(path)) != identity(after):
        raise ValueError(f"{path}: changed while hashing")
    return sha.hexdigest(), blob.hexdigest(), identity(after)


def etag(copy, name):
    meta = copy / ".cache/huggingface/download" / (name + ".metadata")
    return meta.read_text().splitlines()[1] if meta.is_file() else None


def hash_side(root, threads):
    """Hash one tree; return {name: {sha256, blob_sha1, stat}} for every checkpoint file."""
    names = checkpoint_files(root)
    with ThreadPoolExecutor(threads) as pool:
        results = pool.map(lambda name: (name, hash_file(root / name)), names)
        return dict(
            root=str(root),
            files={
                name: dict(sha256=sha, blob_sha1=blob, stat=stat)
                for name, (sha, blob, stat) in results
            },
        )


def build_receipt(canonical_side, copy_side):
    """Merge both sides' hashes into the identity receipt."""
    canonical, copy = Path(canonical_side["root"]), Path(copy_side["root"])
    names = set(canonical_side["files"])
    if names != set(copy_side["files"]) or checkpoint_files(canonical) != checkpoint_files(copy):
        raise ValueError("file names or sizes differ")
    entries = {}
    for name in sorted(names):
        left, right = canonical_side["files"][name], copy_side["files"][name]
        tag = etag(copy, name)
        entry = dict(
            sha256=right["sha256"],
            canonical_stat=left["stat"],
            copy_stat=right["stat"],
            etag=tag,
            etag_match=None if tag is None else tag in (right["sha256"], right["blob_sha1"]),
            equal=left["sha256"] == right["sha256"],
        )
        if name.endswith(".safetensors"):
            entry["header_sha256"] = hashlib.sha256(header(copy / name)).hexdigest()
        entries[name] = entry
    identical = all(e["equal"] and e["etag_match"] is not False for e in entries.values()) and all(
        e["etag_match"] for n, e in entries.items() if n.endswith(".safetensors")
    )
    receipt = dict(
        version=VERSION,
        canonical=str(canonical),
        copy=str(copy),
        identical=identical,
        file_count=len(entries),
        total_bytes=sum(checkpoint_files(copy).values()),
        files=entries,
    )
    # Neither tree may have changed since its side was hashed.
    check_identities(receipt)
    return receipt


def load_receipt(path, canonical):
    receipt = json.loads(Path(path).read_bytes())
    if (
        receipt.get("version") != VERSION
        or receipt["identical"] is not True
        or receipt["canonical"] != str(canonical)
        or not all(entry["equal"] for entry in receipt["files"].values())
    ):
        raise ValueError(
            "source copy receipt does not prove identity with the canonical checkpoint"
        )
    return receipt


def check_identities(receipt):
    """Both trees must hold exactly the receipt's files, each the same instance it hashed."""
    canonical, copy = Path(receipt["canonical"]), Path(receipt["copy"])
    for root, key in ((canonical, "canonical_stat"), (copy, "copy_stat")):
        if set(checkpoint_files(root)) != set(receipt["files"]):
            raise ValueError(f"{root}: checkpoint file set differs from the copy receipt")
        for name, entry in receipt["files"].items():
            if identity(os.stat(root / name)) != entry[key]:
                raise ValueError(f"{root / name}: file differs from the hashed instance")


class MappedTensor(LocalTensor):
    """A safetensors tensor read from a mapping of a receipt-checked descriptor."""

    def __init__(self, local, mapping):
        super().__init__(local.dtype, local.shape, local.data_range)
        self.mapping = mapping

    def mmap_bytes(self):
        # Same contract as LocalTensor.mmap_bytes: a private copy-on-write byte view.
        return np.frombuffer(self.mapping, np.uint8, self.data_range.size, self.data_range.offset)


class VerifiedSource(Source):
    """`Source` over a receipt-proven copy, read only through descriptors checked against it.

    Every non-shard file (index, config, tokenizer, templates) is read once through a
    stat-bracketed descriptor, hashed against the receipt and written to the private `snapshot`
    directory, which becomes `directory` for every path-based reader such as the llama.cpp
    metadata loader. Each shard is opened once; the descriptor's identity must equal the receipt's,
    its header is parsed and hashed from a copy-on-write mapping of that descriptor, and every
    tensor reads the same mapping. A later replacement of a pathname therefore cannot change the
    bytes read. `close` rechecks every held descriptor and both trees' pathname identities.
    """

    def __init__(self, receipt_path, canonical, snapshot):
        self.receipt = load_receipt(receipt_path, canonical)
        check_identities(self.receipt)
        self.copy = Path(self.receipt["copy"])
        snapshot.mkdir(mode=0o700)
        for name, entry in self.receipt["files"].items():
            if name.endswith(".safetensors"):
                continue
            target = snapshot / name
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            target.write_bytes(self._read(name, entry))
        self.directory = snapshot
        self.index = json.loads((snapshot / INDEX).read_bytes())["weight_map"]
        self.headers = {}
        self.descriptors = {}

    def _read(self, name, entry):
        fd = self._open(name, entry)
        try:
            data = bytearray()
            while chunk := os.read(fd, 16 << 20):
                data += chunk
            self._fstat(fd, name, entry)
        finally:
            os.close(fd)
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name}: copy bytes differ from the receipt")
        return bytes(data)

    def _open(self, name, entry):
        fd = os.open(self.copy / name, os.O_RDONLY | os.O_NOFOLLOW)
        self._fstat(fd, name, entry)
        return fd

    @staticmethod
    def _fstat(fd, name, entry):
        if identity(os.fstat(fd)) != entry["copy_stat"]:
            raise ValueError(f"{name}: copy file differs from the hashed instance")

    def descriptor(self, name):
        shard = self.index[name]
        if shard not in self.headers:
            entry = self.receipt["files"][shard]
            fd = self._open(shard, entry)
            self.descriptors[shard] = fd
            mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
            (length,) = struct.unpack_from("<Q", mapping, 0)
            raw = mapping[8 : 8 + length]
            if hashlib.sha256(raw).hexdigest() != entry["header_sha256"]:
                raise ValueError(f"{shard}: safetensors header differs from the receipt")
            self.headers[shard] = {
                key: MappedTensor(
                    LocalTensor(
                        meta["dtype"],
                        tuple(meta["shape"]),
                        LocalTensorRange(
                            self.copy / shard,
                            8 + length + meta["data_offsets"][0],
                            meta["data_offsets"][1] - meta["data_offsets"][0],
                        ),
                    ),
                    mapping,
                )
                for key, meta in json.loads(raw).items()
                if key != "__metadata__"
            }
        return self.headers[shard][name]

    def close(self):
        """Recheck every mapped descriptor and both trees; the mappings stay valid for views."""
        for shard, fd in self.descriptors.items():
            self._fstat(fd, shard, self.receipt["files"][shard])
            os.close(fd)
        self.descriptors = {}
        check_identities(self.receipt)


def publish(path, value):
    staged = path.with_suffix(".partial")
    with staged.open("x") as stream:
        json.dump(value, stream, indent=1, sort_keys=True)
    staged.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    side = commands.add_parser("hash", help="hash one tree into a side file")
    side.add_argument("root", type=Path)
    side.add_argument("out", type=Path)
    side.add_argument("--threads", type=int, default=2)
    merge = commands.add_parser("merge", help="merge canonical and copy sides into a receipt")
    merge.add_argument("canonical_side", type=Path)
    merge.add_argument("copy_side", type=Path)
    merge.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.command == "hash":
        publish(args.out, hash_side(args.root, args.threads))
        return 0
    receipt = build_receipt(
        json.loads(args.canonical_side.read_bytes()), json.loads(args.copy_side.read_bytes())
    )
    publish(args.receipt, receipt)
    bad = [n for n, e in receipt["files"].items() if not e["equal"] or e["etag_match"] is False]
    print(
        json.dumps(
            dict(
                identical=receipt["identical"],
                mismatches=bad,
                files=receipt["file_count"],
                bytes=receipt["total_bytes"],
            )
        )
    )
    return 0 if receipt["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
