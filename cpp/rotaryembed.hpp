#ifndef ROTARYEMBED_HPP
#define ROTARYEMBED_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rotaryembed {
using std::size_t;
using std::uint64_t;

inline constexpr size_t max_elements = 65536;
inline constexpr uint64_t max_position = 2147483647;

struct Matrix {
    size_t rows, cols;
    std::vector<double> data;
};

namespace detail {
inline Matrix apply(const Matrix& x, uint64_t start, size_t heads, double sign) {
    if (!x.rows || !x.cols || x.rows > max_elements / x.cols ||
        x.data.size() != x.rows * x.cols || !heads || x.cols % heads ||
        (x.cols / heads) % 2 || start > max_position ||
        x.rows - 1 > max_position - start)
        throw std::invalid_argument("invalid rotary shape, heads or position");
    for (const double v : x.data)
        if (!std::isfinite(v)) throw std::invalid_argument("nonfinite input");

    Matrix out{x.rows, x.cols, std::vector<double>(x.data.size())};
    const size_t width = x.cols / heads;
    for (size_t j = 0; j < width; j += 2) {
        const double freq = std::pow(10000.0, -static_cast<double>(j) /
                                              static_cast<double>(width));
        for (size_t r = 0; r < x.rows; ++r) {
            const double theta = static_cast<double>(start + r) * freq;
            const double c = std::cos(theta), s = sign * std::sin(theta);
            for (size_t h = 0; h < heads; ++h) {
                const size_t i = r * x.cols + h * width + j;
                const double a = x.data[i], b = x.data[i + 1];
                out.data[i] = a * c - b * s;
                out.data[i + 1] = a * s + b * c;
                if (!std::isfinite(out.data[i]) || !std::isfinite(out.data[i + 1]))
                    throw std::overflow_error("rotated value out of range");
            }
        }
    }
    return out;
}
} // namespace detail

inline Matrix rotate(const Matrix& x, uint64_t start = 0, size_t heads = 1) {
    return detail::apply(x, start, heads, 1.0);
}

inline Matrix backward(const Matrix& dy, uint64_t start = 0, size_t heads = 1) {
    return detail::apply(dy, start, heads, -1.0);
}
} // namespace rotaryembed
#endif
