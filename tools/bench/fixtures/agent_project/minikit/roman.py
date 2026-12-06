"""Roman numerals for integers 1..3999."""

_TABLE = [
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
]


def to_roman(number):
    """Return the canonical Roman numeral of number; raises ValueError outside 1..3999."""
    if not isinstance(number, int) or not 1 <= number <= 3999:
        raise ValueError(f"cannot convert {number!r}")
    parts = []
    for value, symbol in _TABLE:
        count, number = divmod(number, value)
        parts.append(symbol * count)
    return "".join(parts)


def from_roman(text):
    """Parse a canonical Roman numeral; raises ValueError for any non-canonical spelling."""
    if not isinstance(text, str) or not text:
        raise ValueError(f"not a Roman numeral: {text!r}")
    number, index = 0, 0
    for value, symbol in _TABLE:
        while text.startswith(symbol, index):
            number += value
            index += len(symbol)
    if index != len(text) or not 1 <= number <= 3999 or to_roman(number) != text:
        raise ValueError(f"not a Roman numeral: {text!r}")
    return number
