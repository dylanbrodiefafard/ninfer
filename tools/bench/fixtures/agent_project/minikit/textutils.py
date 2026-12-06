"""Text helpers."""

import re


def slugify(text):
    """Lowercase ASCII slug: runs of non-alphanumerics become one hyphen, no edge hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def count_words(text):
    """Number of whitespace-separated words."""
    return len(text.split())


def wrap(text, width):
    """Greedy word wrap into lines of at most width characters.

    Words longer than width occupy a line of their own. Whitespace runs collapse to one space.
    Raises ValueError when width < 1.
    """
    if width < 1:
        raise ValueError("width must be positive")
    lines, current = [], ""
    for word in text.split():
        if current and len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines
