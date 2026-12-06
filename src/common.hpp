#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace mm {

using Matrix = std::vector<double>;

inline double generate(uint64_t row, uint64_t col, uint64_t seed) {
    uint64_t z = (row << 32 | col) + seed * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

inline Matrix random_matrix(size_t n, uint64_t seed) {
    Matrix m(n * n);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) m[i * n + j] = generate(i, j, seed);
    return m;
}

inline void classic_accumulate(const double* a, const double* b, double* c, size_t n) {
    for (size_t i = 0; i < n; i++)
        for (size_t k = 0; k < n; k++) {
            const double aik = a[i * n + k];
            const double* brow = b + k * n;
            double* crow = c + i * n;
            for (size_t j = 0; j < n; j++) crow[j] += aik * brow[j];
        }
}

inline void classic(const double* a, const double* b, double* c, size_t n) {
    std::fill(c, c + n * n, 0.0);
    classic_accumulate(a, b, c, n);
}

struct Difference {
    double absolute;
    double relative;
};

inline Difference compare(const double* x, const double* reference, size_t count) {
    double worst = 0.0, scale = 0.0;
    for (size_t i = 0; i < count; i++) {
        worst = std::max(worst, std::fabs(x[i] - reference[i]));
        scale = std::max(scale, std::fabs(reference[i]));
    }
    return {worst, worst / scale};
}

constexpr double kRelativeTolerance = 1e-8;

inline void require_correct(const char* name, size_t n, Difference d) {
    if (!(d.relative <= kRelativeTolerance)) {
        std::fprintf(stderr, "WRONG RESULT %s n=%zu abs=%.3e rel=%.3e\n", name, n, d.absolute, d.relative);
        std::exit(2);
    }
}

inline double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

inline int repetitions_for(size_t n) {
    if (n <= 512) return 15;
    if (n <= 1024) return 7;
    return 5;
}

}
