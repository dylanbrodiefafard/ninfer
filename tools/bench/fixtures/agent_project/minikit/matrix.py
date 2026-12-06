"""Matrices as lists of equal-length row lists."""


def shape(matrix):
    """(rows, columns); raises ValueError for ragged or empty matrices."""
    if not matrix or not matrix[0] or any(len(row) != len(matrix[0]) for row in matrix):
        raise ValueError("matrix must be non-empty and rectangular")
    return len(matrix), len(matrix[0])


def transpose(matrix):
    rows, columns = shape(matrix)
    return [[matrix[r][c] for r in range(rows)] for c in range(columns)]


def multiply(left, right):
    """Matrix product; raises ValueError when the inner dimensions differ."""
    n, k = shape(left)
    k2, m = shape(right)
    if k != k2:
        raise ValueError("inner dimensions differ")
    return [[sum(left[i][x] * right[x][j] for x in range(k)) for j in range(m)] for i in range(n)]
