#include "rotaryembed.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static re_status apply(re_matrix x, uint64_t start, size_t heads,
                       re_matrix out, double direction) {
    if (!x.data || !out.data || !x.rows || !x.cols ||
        x.rows > RE_MAX_ELEMENTS / x.cols || x.count != x.rows * x.cols ||
        x.rows != out.rows || x.cols != out.cols || x.count != out.count ||
        !heads || x.cols % heads || (x.cols / heads) % 2 ||
        start > RE_MAX_POSITION || x.rows - 1 > RE_MAX_POSITION - start)
        return RE_INVALID;

    for (size_t i = 0; i < x.count; ++i)
        if (!isfinite(x.data[i])) return RE_INVALID;

    if (x.count > SIZE_MAX / sizeof(double)) return RE_RANGE;
    double *tmp = malloc(x.count * sizeof(double));
    if (!tmp) return RE_ALLOC;
    const size_t width = x.cols / heads;
    /* All heads use the same angle for a given row and pair. */
    for (size_t j = 0; j < width; j += 2) {
        const double freq = pow(10000.0, -(double)j / (double)width);
        for (size_t r = 0; r < x.rows; ++r) {
            const double theta = (double)(start + r) * freq;
            const double c = cos(theta), s = direction * sin(theta);
            for (size_t k = r * x.cols + j; k < (r + 1) * x.cols; k += width) {
                const double a = x.data[k], b = x.data[k + 1];
                tmp[k] = a * c - b * s;
                tmp[k + 1] = a * s + b * c;
                if (!isfinite(tmp[k]) || !isfinite(tmp[k + 1])) {
                    free(tmp);
                    return RE_RANGE;
                }
            }
        }
    }
    memcpy(out.data, tmp, x.count * sizeof(double));
    free(tmp);
    return RE_OK;
}

re_status re_rotate(re_matrix x, uint64_t start, size_t heads, re_matrix out) {
    return apply(x, start, heads, out, 1.0);
}

re_status re_backward(re_matrix dy, uint64_t start, size_t heads, re_matrix dx) {
    return apply(dy, start, heads, dx, -1.0);
}
