"""Build an IQ4_NL scale baseline index in one rate-limited pass over the Engram body."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from tools.convert.deepseek_v4_1_flash.engram_tier import (
    FORMAT,
    HEADER_BYTES,
    PAGE_BYTES,
    ROW_BYTES,
    ROWS_PER_PAGE,
)

from .engram import NUM_EMBEDDINGS

ROWS = sum(NUM_EMBEDDINGS)
CHUNK_PAGES = 2048


def read_header(stream):
    header = json.loads(stream.read(HEADER_BYTES).split(b"\0", 1)[0])
    pages = -(-ROWS // ROWS_PER_PAGE)
    expected = {
        "format": FORMAT,
        "version": 1,
        "rows": ROWS,
        "row_bytes": ROW_BYTES,
        "row_codec": "IQ4_NL",
        "page_bytes": PAGE_BYTES,
        "rows_per_page": ROWS_PER_PAGE,
        "pages_offset": HEADER_BYTES,
        "pages": pages,
    }
    if any(header.get(key) != value for key, value in expected.items()):
        raise ValueError("unsupported Engram table layout")
    return header


def scale_bits(pages, count):
    # Each IQ4_NL block starts with an FP16 scale. The largest absolute block
    # scale is the row-scale proxy; FP16 magnitudes order by their unsigned bits.
    blocks = np.ndarray(
        (len(pages) // PAGE_BYTES, ROWS_PER_PAGE, ROW_BYTES // 18),
        dtype="<u2",
        buffer=pages,
        strides=(PAGE_BYTES, ROW_BYTES, 18),
    )
    return np.max(blocks & 0x7FFF, axis=2).ravel()[:count]


def advise_consumed(stream, start, length):
    os.posix_fadvise(stream.fileno(), start, length, os.POSIX_FADV_DONTNEED)


def throttle(started, read_bytes, bytes_per_second):
    time.sleep(max(0, read_bytes / bytes_per_second - (time.monotonic() - started)))


def scan(table, index, bytes_per_second):
    with table.open("rb", buffering=0) as src:
        header = read_header(src)
        with index.open("xb", buffering=1 << 20) as out:
            try:
                # The hot section can change independently of the base rows.
                out.write(json.dumps(header["source"], sort_keys=True).encode() + b"\n")
                started = time.monotonic()
                for page in range(0, header["pages"], CHUNK_PAGES):
                    count = min(CHUNK_PAGES, header["pages"] - page)
                    data = src.read(count * PAGE_BYTES)
                    if len(data) != count * PAGE_BYTES:
                        raise ValueError("truncated Engram body")
                    rows = min(count * ROWS_PER_PAGE, ROWS - page * ROWS_PER_PAGE)
                    bits = scale_bits(data, rows)
                    if np.any(bits >= 0x7C00):
                        raise ValueError("nonfinite IQ4_NL scale")
                    out.write(bits.astype("<u2", copy=False).tobytes())
                    advise_consumed(src, HEADER_BYTES + page * PAGE_BYTES, len(data))
                    throttle(started, (page + count) * PAGE_BYTES, bytes_per_second)
            except BaseException:
                index.unlink()
                raise


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--read-mib-per-second", type=int, default=96)
    args = parser.parse_args()
    if args.read_mib_per_second < 1:
        parser.error("--read-mib-per-second must be positive")
    scan(args.table, args.out, args.read_mib_per_second << 20)


if __name__ == "__main__":
    main()
