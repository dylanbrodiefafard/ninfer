"""Closed integer intervals given as (start, end) tuples with start <= end."""


def merge_intervals(intervals):
    """Merge overlapping or touching intervals; returns a sorted list of tuples."""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def total_length(intervals):
    """Length of the union of the intervals, counting end - start for each merged piece."""
    return sum(end - start for start, end in merge_intervals(intervals))
