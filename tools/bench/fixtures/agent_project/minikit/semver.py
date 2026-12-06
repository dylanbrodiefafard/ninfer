"""Semantic version strings MAJOR.MINOR.PATCH with non-negative integer parts."""


def parse(version):
    """Return (major, minor, patch); raises ValueError for anything else."""
    parts = version.split(".")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ValueError(f"invalid version: {version!r}")
    return tuple(int(part) for part in parts)


def compare(left, right):
    """Return -1, 0 or 1 as left is older than, equal to or newer than right."""
    a, b = parse(left), parse(right)
    return (a > b) - (a < b)
