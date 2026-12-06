"""Descriptive statistics over non-empty sequences of numbers."""

from collections import Counter


def mean(values):
    if not values:
        raise ValueError("mean of empty data")
    return sum(values) / len(values)


def median(values):
    """Middle value of the sorted data; the mean of the two middle values for even lengths."""
    if not values:
        raise ValueError("median of empty data")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def mode(values):
    """Most common value; the smallest of the most common values on ties."""
    if not values:
        raise ValueError("mode of empty data")
    counts = Counter(values)
    best = max(counts.values())
    return min(value for value, count in counts.items() if count == best)
