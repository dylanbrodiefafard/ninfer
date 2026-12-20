"""Read each weight-scan job once, without retaining the full scan in RAM."""

import hashlib
import json
from pathlib import Path


def unique_scan_jobs(paths):
    """Keep the first equivalent rerun of each job; reject disagreements in scan data."""
    seen = {}
    for name in paths:
        with Path(name).open() as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                key = tuple(row["job"])
                # Elapsed time describes the execution, not the measured tensor data.
                content = json.dumps({k: v for k, v in row.items() if k != "secs"}, sort_keys=True)
                digest = hashlib.sha256(content.encode()).digest()
                if key not in seen:
                    seen[key] = digest
                    yield row
                elif digest != seen[key]:
                    raise ValueError(f"{name}:{number}: conflicting repeated scan job {key}")
