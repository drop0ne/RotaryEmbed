#include "rotaryembed.hpp"
#include <cfloat>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>

namespace re = rotaryembed;
using re::Matrix;
using std::size_t;
#define CHECK(e) do { if (!(e)) { std::cerr << "C++ line " << __LINE__ << ": " #e "\n"; std::exit(1); } } while (0)

static void invalid() {
    const Matrix x{2,2,{1,2,3,4}};
    const auto reject = [](const Matrix& m, std::uint64_t start, size_t heads) {
        try { re::rotate(m,start,heads); CHECK(false); }
        catch (const std::invalid_argument&) {}
    };
    reject({0,2,{}},0,1);
    reject({1,0,{}},0,1);
    reject({1,3,{1,2,3}},0,1);
    reject({1,2,{1}},0,1);
    reject({1,2,{1,2,3}},0,1);
    reject({SIZE_MAX,2,{}},0,1);
    reject({1,SIZE_MAX,{}},0,1);
    reject({32769,2,std::vector<double>(65538)},0,1);
    reject({1,2,{0,std::numeric_limits<double>::quiet_NaN()}},0,1);
    reject({1,2,{0,std::numeric_limits<double>::infinity()}},0,1);
    reject(x,0,0);
    reject(x,0,2);
    reject(x,0,SIZE_MAX);
    reject(x,re::max_position,1);
    reject(x,UINT64_MAX,1);
    try { re::backward({1,2,{DBL_MAX,DBL_MAX}},1); CHECK(false); }
    catch (const std::overflow_error&) {}
}

int main() {
    invalid();
    Matrix a{256,256,std::vector<double>(re::max_elements)};
    for (size_t i=0; i<a.data.size(); ++i)
        a.data[i] = static_cast<double>(i%113) / 113.0;
    const auto offset = re::max_position - 255;
    for (size_t h=1; h<=128; h*=2) {
        auto b = re::backward(re::rotate(a,offset,h),offset,h);
        for (size_t i=0; i<a.data.size(); ++i)
            CHECK(std::abs(a.data[i]-b.data[i]) < 2e-15);
    }

    size_t rows, cols, heads;
    std::uint64_t start;
    std::cout << std::setprecision(17);
    while (std::cin >> rows >> cols >> start >> heads) {
        CHECK(rows && cols && rows <= re::max_elements / cols);
        Matrix x{rows,cols,std::vector<double>(rows*cols)};
        for (double& v : x.data) CHECK(std::cin >> v);
        for (double v : re::rotate(x,start,heads).data) std::cout << ' ' << v;
        for (double v : re::backward(x,start,heads).data) std::cout << ' ' << v;
        std::cout << '\n';
    }
    return std::cin.eof() ? 0 : 1;
}
