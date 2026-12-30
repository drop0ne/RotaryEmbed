# RotaryEmbed 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

RotaryEmbed applies rotary position embeddings (RoPE) to query and key
matrices. It includes separate C11, header-only C++17 and Python 3.9+
implementations. Each runs offline using its language’s standard library.

## Layout and behavior

A matrix holds one token per row. The columns contain contiguous heads
of equal, even width `d = cols / heads`. Position `p = start + row` advances
by one per token. Each head uses the same fixed frequencies. For every
even coordinate `j` within a head, rotate the adjacent pair `(a, b)` by

~~~
theta = p * 10000^(-j / d)
out   = (a cos(theta) - b sin(theta), a sin(theta) + b cos(theta))
~~~

Apply this operation separately to queries and keys before computing
attention scores. Leave values unchanged. The per-head dot product of a
query at position 5 and a key at position 8 equals the dot product of the
original query and a key rotated by 3 positions, up to roundoff. For
incremental decoding, pass the first absolute position of each chunk.
Rotate each cached key only once.

The backward operation applies the transposed rotation to an upstream
gradient. It also inverts the forward rotation. Positions and head count are
fixed parameters. The API handles adjacent pairs, with no split-half layout,
frequency scaling, projections, masking or attention computation.

## Python

Add `python` to the module search path.

```python
from rotaryembed import rotate, backward

q = [[1, 0, 0, 1], [0, 1, 1, 0]]
k = [[1, 1, 2, 0], [0, 1, 0, 2]]
rq = rotate(q, start=5, heads=2)
rk = rotate(k, start=5, heads=2)
dq = backward([[1, 0, 0, 0], [0, 1, 0, 0]], start=5, heads=2)
```

Use rectangular sequences of finite integer or floating-point values.
Booleans are excluded. Both functions return tuples of tuples of floats.
Defaults are `start=0` and `heads=1`. Input errors raise `TypeError` or
`ValueError`. Values outside the representable range can raise `OverflowError`.

## C11

From the repository root, compile with
`cc -std=c11 -Ic example.c c/rotaryembed.c -lm`.

```c
#include "rotaryembed.h"
int main(void) {
    double a[] = {1, 0, 0, 1}, b[4], c[4];
    re_matrix x = {1,4,4,a}, y = {1,4,4,b}, z = {1,4,4,c};
    if (re_rotate(x, 5, 2, y) != RE_OK) return 1;
    return re_backward(y, 5, 2, z) == RE_OK ? 0 : 2;
}
```

Each matrix has `{rows, cols, count, data}` with exactly `rows * cols`
contiguous row-major doubles. Supply disjoint input and output buffers
of the same shape. The caller guarantees actual capacity and nonoverlap.
The implementation checks declared sizes, reads the input and writes the
output only after success. A scratch buffer holds one matrix.
`RE_INVALID` flags bad inputs, `RE_RANGE` flags overflow and `RE_ALLOC`
signals allocation failure.

## C++17

Compile with `c++ -std=c++17 -Icpp example.cpp`.

```cpp
#include "rotaryembed.hpp"
int main() {
    namespace re = rotaryembed;
    re::Matrix x{1, 4, {1, 0, 0, 1}};
    auto y = re::rotate(x, 5, 2);
    auto restored = re::backward(y, 5, 2);
    return restored.cols == x.cols ? 0 : 1;
}
```

Supply an exact row-major vector. Each call returns a fresh matrix.
Optional arguments default to start 0 and one head. Invalid inputs raise
`std::invalid_argument` and arithmetic overflow raises `std::overflow_error`.

## Bounds and verification

- At most 65,536 finite doubles per matrix. Both dimensions must be positive.
- Positions range from 0 through 2,147,483,647 inclusive, including the final row.
- Use default IEEE floating-point behavior. Large absolute positions may lose
  phase precision, and math libraries can differ in their last bits.
- Work is linear in the element count. This is a CPU reference implementation.

Run `make test` on Linux with GNU Make, C11 and C++17 compilers with AddressSanitizer
and UndefinedBehaviorSanitizer, and Python 3.9+. `make check` runs the ordinary
build. `make sanitize` repeats the checks with instrumented native binaries and
leak detection disabled. `make clean` removes the local build directory.

The test driver checks each language against complex-number rotations using
2,271 deterministic fixtures, including perturbations for 1,024 central
differences and 64 relative-position checks. It exercises invalid shapes,
nonfinite values and overflow. Eight full-size round trips at the upper
position boundary cover 524,288 input elements per language across one
through 128 heads in powers of two.
