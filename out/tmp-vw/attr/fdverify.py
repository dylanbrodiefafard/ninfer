"""Exit 0 only if both finite-difference reports exist and every required check passed.
Pass: rel_err <= 2e-3, or both values are numerically zero (|x| < 1e-6, a structurally zero
gradient such as the layer-0 pre-mix with identical streams). Prints check names and numbers."""

import json
import sys
from pathlib import Path

priv = Path(sys.argv[1])
ok = True
need = {
    "a": ["replay-from-checkpoint"]
    + [f"L{L} {k}" for L in range(4) for k in ("dX", "dpre", "dout")],
    "b": [
        "replay-from-checkpoint",
        "L20 dX",
        "L20 dpre",
        "L20 dout",
        "L20 dX prefix rows only (via compressed rows)",
        "L21 dX",
        "L21 dpre",
        "L21 dout",
    ],
}
for part in ("a", "b"):
    f = priv / f"fd-{part}.json"
    if not f.exists():
        print(f"part {part}: MISSING {f.name}")
        ok = False
        continue
    checks = {c["check"]: c for c in json.loads(f.read_text())["checks"]}
    names = need[part] + [n for n in checks if n.startswith("unit ")]
    kinds = {k for n in checks if n.startswith("unit ") for k in ("iq", "pruned") if f"({k})" in n}
    if kinds != {"iq", "pruned"}:
        print(f"part {part}: unit checks missing a class (have {sorted(kinds)})")
        ok = False
    for n in names:
        c = checks.get(n)
        if c is None:
            print(f"part {part}: MISSING {n}")
            ok = False
            continue
        zero = max(map(abs, c["analytic"] + c["fd"])) < 1e-6
        good = c["rel_err"] <= 2e-3 or zero
        ok &= good
        print(
            f"part {part}: {'pass' if good else 'FAIL'} {n} rel {c['rel_err']:.2e}{' (zero)' if zero else ''}"
        )
print("FD VERDICT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
