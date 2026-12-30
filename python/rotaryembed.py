"""Adjacent-pair rotary embeddings on rows of tokens."""
from collections.abc import Sequence
import math

MAX_ELEMENTS = 65536
MAX_POSITION = 2147483647


def _length(row):
    if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
        raise TypeError("expected a sequence")
    return len(row)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("expected a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite input")
    return value


def _apply(x, start, heads, sign):
    if type(start) is not int or type(heads) is not int:
        raise TypeError("start and heads must be integers")
    rows = _length(x)
    if not 1 <= rows <= MAX_ELEMENTS // 2 or not 0 <= start <= MAX_POSITION - rows + 1:
        raise ValueError("invalid row count or position")
    cols = _length(x[0])
    if not 1 <= heads <= cols <= MAX_ELEMENTS // rows or cols % (2 * heads):
        raise ValueError("expected one even width per head")

    width = cols // heads
    frequencies = tuple(math.pow(10000.0, -j / width) for j in range(0, width, 2))
    result = []
    for r in range(rows):
        row = x[r]
        if _length(row) != cols:
            raise ValueError("ragged input")
        out = [0.0] * cols
        for j, freq in enumerate(frequencies):
            theta = (start + r) * freq
            c, s = math.cos(theta), sign * math.sin(theta)
            for k in range(2 * j, cols, width):
                a, b = _number(row[k]), _number(row[k + 1])
                u, v = a * c - b * s, a * s + b * c
                if not math.isfinite(u) or not math.isfinite(v):
                    raise OverflowError("rotated value out of range")
                out[k], out[k + 1] = u, v
        result.append(tuple(out))
    return tuple(result)


def rotate(x, start=0, heads=1):
    """Rotate each token row at position start + row index."""
    return _apply(x, start, heads, 1.0)


def backward(dy, start=0, heads=1):
    """Apply the transposed rotation to input gradients or undo rotate."""
    return _apply(dy, start, heads, -1.0)
