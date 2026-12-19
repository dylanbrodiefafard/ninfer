"""Run the paired audited KL gate on families not used for super-expert selection."""

import sys
from pathlib import Path

from stage1 import load
from stage1_kl import replay

if __name__ == "__main__":
    work, keep, confirmation = map(Path, sys.argv[1:])
    replay(work, keep, candidate="decomp", exclude=load(confirmation)["reserved_families"])
