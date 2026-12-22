"""Run c3fwd.py, unchanged, on the production pack 03u4n instead of its built-in candidate 2.

c3fwd takes its keep list and packed weights from the directory in its RUN constant. `packed`
therefore means 03u4n's decomp profile as served, and `prsrc` means the experts that 03u4n keeps,
at source precision, with source dense tensors. `full` keeps all 384 experts per layer.

usage: run_news.py [--run RUN_NAME] C3FWD_ARGS...
"""

import sys

import c3fwd

RUN = "max-max-1214-protected-03u4n"


def main():
    args = sys.argv[1:]
    name = RUN
    if args[:1] == ["--run"]:
        name, args = args[1], args[2:]
    c3fwd.RUN = c3fwd.TMPVW / "runs" / name
    if not (c3fwd.RUN / "step2/superset.ninfer").is_file():
        raise SystemExit(f"no pack in {c3fwd.RUN}")
    print("pack", c3fwd.RUN.resolve(), flush=True)
    sys.argv[1:] = args
    c3fwd.main()


if __name__ == "__main__":
    main()
