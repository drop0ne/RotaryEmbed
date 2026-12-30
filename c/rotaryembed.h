#ifndef ROTARYEMBED_H
#define ROTARYEMBED_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define RE_MAX_ELEMENTS 65536u
#define RE_MAX_POSITION UINT32_C(2147483647)

typedef struct {
    size_t rows, cols, count;
    double *data;
} re_matrix;
typedef enum { RE_OK, RE_INVALID, RE_RANGE, RE_ALLOC } re_status;

/* Row-major tokens by features. Use disjoint input and output arrays with
   count == rows * cols. Each contiguous head must have even width.
   The output remains unchanged if a call fails. */
re_status re_rotate(re_matrix x, uint64_t start, size_t heads, re_matrix out);
re_status re_backward(re_matrix dy, uint64_t start, size_t heads, re_matrix dx);

#ifdef __cplusplus
}
#endif
#endif
