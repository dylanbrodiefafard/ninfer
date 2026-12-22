"""Service cost of MXB3 and MXFP4 relative to IQ2_XS from run.sh's four bench logs.

Usage: python3 summarize.py RESULTS_DIR [--homogeneous]

For every mode and extent, the chained time per call of each codec pair (mean of the two legs, and
their spread), its record rate, and the seconds per encoded byte of MXB3 and MXFP4 records over
those of IQ2_XS, which is what `helper_service` in ninfer/ops/iq_expert_record.h holds. The MXFP4
plane ratios replace one plane at a time: the added time of an MXFP4 plane is charged to its bytes.

--homogeneous prints the record rate, the time per call and the time per byte over IQ2_XS of every
codec whose two planes share it, whatever codecs the logs hold.
"""

import re
import sys
from pathlib import Path

SEGMENT_BYTES = {"IQ2_XS": 74, "MXB3": 105, "MXFP4": 136}  # of 256 weights
GATE_UP = {codec: 288 * 20 * 16 * size for codec, size in SEGMENT_BYTES.items()}
DOWN = {codec: 320 * 9 * 16 * size for codec, size in SEGMENT_BYTES.items()}
X, B, M = "IQ2_XS", "MXB3", "MXFP4"


def read(path: Path) -> dict[tuple[str, str, int], tuple[float, float]]:
    rows = {}
    pair = None
    for line in path.read_text().splitlines():
        if header := re.match(r"(\w+)/(\w+): record", line):
            pair = header.groups()
        elif row := re.search(r"T=(\d+)\s+call.*chained\s+([\d.]+) us.*\(([\d.]+) MB", line):
            rows[(*pair, int(row[1]))] = (float(row[2]), float(row[3]))
    if not rows:
        raise SystemExit(f"{path}: no timings")
    return rows


def homogeneous(root: Path) -> None:
    for mode in ("uniform", "routed"):
        a, b = read(root / f"{mode}-a.log"), read(root / f"{mode}-b.log")
        if a.keys() != b.keys():
            raise SystemExit(f"{mode}: the two legs timed different cells")
        for tokens in sorted({key[2] for key in a}):
            print(f"{mode} T={tokens}")
            base = None
            for gate, down, t in a:
                if t != tokens or gate != down:
                    continue
                legs = [a[(gate, down, t)], b[(gate, down, t)]]
                rates = [mb / us * 1e3 for us, mb in legs]
                rate = sum(rates) / 2
                base = base or rate  # the forward leg starts with IQ2_XS
                print(
                    f"  {gate:8s} {rate:6.1f} GB/s  {sum(us for us, _ in legs) / 2:8.2f} us/call"
                    f"  time per byte {base / rate:.3f}"
                    f"  legs {100 * abs(rates[0] - rates[1]) / rate:.1f}%"
                )


def main() -> None:
    root = Path(sys.argv[1])
    if "--homogeneous" in sys.argv[2:]:
        homogeneous(root)
        return
    for mode in ("uniform", "routed"):
        a, b = read(root / f"{mode}-a.log"), read(root / f"{mode}-b.log")
        if a.keys() != b.keys():
            raise SystemExit(f"{mode}: the two legs timed different cells")
        print(f"{mode}: GB/s of records by pair, then time per byte over IQ2_XS")
        for tokens in sorted({key[2] for key in a}):
            rate, per_record, spread = {}, {}, 0.0
            for pair in ((X, X), (B, B), (M, M), (M, X), (X, M)):
                first, second = a[(*pair, tokens)], b[(*pair, tokens)]
                rates = [mb / us * 1e3 for us, mb in (first, second)]
                rate[pair] = sum(rates) / 2
                spread = max(spread, abs(rates[0] - rates[1]) / rate[pair])
                # Seconds of one record; routed legs draw different routes, so use the rate.
                per_record[pair] = (GATE_UP[pair[0]] + DOWN[pair[1]]) / rate[pair]
            base = 1 / rate[(X, X)]
            gate = base * GATE_UP[X] + per_record[(M, X)] - per_record[(X, X)]
            down = base * DOWN[X] + per_record[(X, M)] - per_record[(X, X)]
            print(
                f"  T={tokens:<4d}"
                + "".join(f" {p[0]}/{p[1]} {rate[p]:6.1f}" for p in rate)
                + f"  MXB3 {rate[(X, X)] / rate[(B, B)]:.3f}"
                + f"  MXFP4 {rate[(X, X)] / rate[(M, M)]:.3f}"
                + f"  gate|up {gate / GATE_UP[M] / base:.3f}  down {down / DOWN[M] / base:.3f}"
                + f"  leg spread {100 * spread:.1f}%"
            )


if __name__ == "__main__":
    main()
