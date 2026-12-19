"""Prove the media-pool 1214 source copy is byte-identical to the canonical NVMe checkpoint.

Every file of the copy is hashed in full and checked against the Hugging Face download etag
recorded beside it (LFS SHA-256 for shards, git blob SHA-1 for small files). The canonical copy
is checked without streaming its 476 GB: same names and sizes, identical safetensors headers for
every shard, full SHA-256 of every non-shard file, and full SHA-256 of a fixed shard sample.
The receipt records each copy file's (size, mtime_ns, inode) so a later reader can bind it.
"""

import hashlib
import json
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CANONICAL = Path("/ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214")
COPY = Path("/mnt/mediapool/jared_things/local_llm/models/deepseek_v4.1_flash_1214")
# Header shard, the BF16 embedding shard, one ordinary routed-expert shard and the last shard.
SAMPLE = (
    "model-00001-of-00048.safetensors",
    "model-00002-of-00048.safetensors",
    "model-00024-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
)


# Download bookkeeping and interpreter caches are not checkpoint content.
IGNORED = frozenset((".cache", "__pycache__"))


def files(root):
    out = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if IGNORED.intersection(rel.parts) or not path.is_file():
            continue
        out[str(rel)] = path.stat().st_size
    return out


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def blob_sha1(path):
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def header(path):
    with path.open("rb") as stream:
        (n,) = struct.unpack("<Q", stream.read(8))
        return stream.read(n)


def etag(name):
    meta = COPY / ".cache/huggingface/download" / (name + ".metadata")
    return meta.read_text().splitlines()[1] if meta.is_file() else None


def check_copy(name):
    path = COPY / name
    tag = etag(name)
    if name.endswith(".safetensors"):
        actual = sha256(path)
    else:
        actual = blob_sha1(path) if tag and len(tag) == 40 else sha256(path)
    stat = path.stat()
    print(f"hashed {name}", flush=True)
    return name, dict(
        digest=actual,
        etag=tag,
        etag_match=tag == actual if tag else None,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        inode=stat.st_ino,
    )


def main(out):
    canonical, copy = files(CANONICAL), files(COPY)
    if canonical != copy:
        raise SystemExit("file names or sizes differ")
    shards = [n for n in copy if n.endswith(".safetensors")]
    headers_equal = all(header(CANONICAL / n) == header(COPY / n) for n in shards)
    small = {n: sha256(CANONICAL / n) == sha256(COPY / n) for n in copy if n not in shards}
    with ThreadPoolExecutor(2) as pool:
        copy_files = dict(pool.map(check_copy, sorted(copy, key=lambda n: -copy[n])))
    sample = {n: sha256(CANONICAL / n) == copy_files[n]["digest"] for n in SAMPLE}
    unverified = [n for n, v in copy_files.items() if v["etag_match"] is None]
    receipt = dict(
        canonical=str(CANONICAL),
        copy=str(COPY),
        file_count=len(copy),
        total_bytes=sum(copy.values()),
        shards=len(shards),
        safetensors_headers_equal=headers_equal,
        small_files_sha256_equal=all(small.values()),
        canonical_sample_sha256_equal=sample,
        copy_etag_mismatches=[n for n, v in copy_files.items() if v["etag_match"] is False],
        copy_without_etag=unverified,
        files=copy_files,
    )
    receipt["identical"] = bool(
        headers_equal
        and all(small.values())
        and all(sample.values())
        and not receipt["copy_etag_mismatches"]
        and all(copy_files[n]["etag_match"] for n in shards)
    )
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, out)
    print(json.dumps({k: v for k, v in receipt.items() if k != "files"}, indent=1))
    return 0 if receipt["identical"] else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
