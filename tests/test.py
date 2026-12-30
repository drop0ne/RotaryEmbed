"""Common fixtures and an independent complex-number oracle."""
import cmath
import math
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import rotaryembed as re


def check(condition, label):
    if not condition:
        raise RuntimeError(label)


def flat(rows):
    return [value for row in rows for value in row]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def reject_invalid():
    m = [[1, 2], [3, 4]]
    for args in [(None,), ([],), ([[]],), ([[1, 2], [3]],), ([[1, 2, 3]],),
                 (m, -1), (m, re.MAX_POSITION), (m, 2**64), (m, True),
                 (m, 0, False), (m, 0, 0), (m, 0, 1.5), (m, 0, 2), (m, 0, 3),
                 ([[0, True]],), ([[0, math.nan]],), ([[math.inf, 1]],),
                 ([[0, "x"]],), ([range(65538)],), ([[0, 1]] * 32769,)]:
        for op in (re.rotate, re.backward):
            try:
                op(*args)
            except (ValueError, TypeError):
                continue
            raise RuntimeError("accepted invalid input")
    for op in (re.rotate, re.backward):
        try:
            op([[sys.float_info.max] * 2], 1)
        except OverflowError:
            continue
        raise RuntimeError("accepted overflow")


def stress():
    a = [[(256 * i + j) % 113 / 113 for j in range(256)] for i in range(256)]
    start = re.MAX_POSITION - 255
    for heads in (1, 2, 4, 8, 16, 32, 64, 128):
        y = re.rotate(a, start, heads)
        recovered = re.backward(y, start, heads)
        check(max(abs(x - z) for x, z in zip(flat(a), flat(recovered))) < 2e-15,
              "round trip")


def reference(x, start, heads, sign):
    # A complex phase advances by 1 / 10000^(pair index / pairs per head).
    pairs = len(x[0]) // (2 * heads)
    result = []
    for r, row in enumerate(x):
        for k in range(0, len(row), 2):
            scale = 10000 ** ((k // 2 % pairs) / pairs)
            z = complex(row[k], row[k + 1]) * cmath.exp(sign * 1j * (start + r) / scale)
            result.extend((z.real, z.imag))
    return result


def fixtures():
    rng = random.Random(791)
    cases, grad, relative = [], [], []

    def record(x, start, heads):
        cases.append((x, start, heads))
        return len(cases) - 1

    for width in (2, 4, 6, 8, 24):
        for heads in (1, 2, 3):
            x = [[rng.uniform(-1, 1) for _ in range(width * heads)] for _ in range(3)]
            record(x, 0, heads)
            record(x, 173, heads)
    record([[1, 2, 3, 4]], re.MAX_POSITION, 2)
    for trial in range(64):
        start = rng.randrange(4096)
        heads = (1, 2, 4)[trial % 3]
        x = [[rng.uniform(-1, 1) for _ in range(8)] for _ in range(2)]
        key = [[rng.uniform(-1, 1) for _ in range(8)]]
        base = record(x, start, heads)
        relative.append((base, record(key, start + 13, heads), record(key, 13, heads)))
        for i in range(16):
            a, b = [row[:] for row in x], [row[:] for row in x]
            r, k = divmod(i, 8)
            a[r][k] += 1e-5
            b[r][k] -= 1e-5
            grad.append((base, i, record(a, start, heads), record(b, start, heads)))
    return cases, grad, relative


def evaluate(program, cases):
    if program is None:
        return [flat(re.rotate(*case)) + flat(re.backward(*case)) for case in cases]
    data = "".join(" ".join(map(str, [len(x), len(x[0]), start, heads] + flat(x))) + "\n"
                   for x, start, heads in cases)
    run = subprocess.run([program], text=True, input=data, stdout=subprocess.PIPE,
                         timeout=90, check=True)
    return [list(map(float, line.split())) for line in run.stdout.splitlines()]


def main():
    reject_invalid()
    stress()
    cases, gradients, relative = fixtures()
    oracle = [reference(*case, 1) + reference(*case, -1) for case in cases]
    for program in [None] + sys.argv[1:]:
        result = evaluate(program, cases)
        check(len(result) == len(oracle), "missing cases")
        for actual, expected in zip(result, oracle):
            check(len(actual) == len(expected), "wrong shape")
            check(all(abs(x - y) < 3e-12 for x, y in zip(actual, expected)), "rotation")
        for base, i, plus, minus in gradients:
            # Freeze the original x as the upstream vector for this scalar loss.
            dy = flat(cases[base][0])
            numeric = (dot(result[plus][:16], dy) - dot(result[minus][:16], dy)) / 2e-5
            check(abs(numeric - result[base][16 + i]) < 2e-9, "gradient")
        for q, k, delta in relative:
            x, _, heads = cases[q]
            width = 8 // heads
            for lo in range(0, 8, width):
                block = slice(lo, lo + width)
                lhs = dot(result[q][block], result[k][block])
                rhs = dot(x[0][block], result[delta][block])
                check(abs(lhs - rhs) < 3e-12, "relative position")
        print(program or "Python", len(cases), "fixtures,", len(gradients),
              "gradients,", len(relative), "relative-dot cases, 524288 stress elements PASS")


if __name__ == "__main__":
    main()
