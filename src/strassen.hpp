#pragma once
#include <omp.h>

#include "common.hpp"

namespace mm {

constexpr size_t kLeafThreshold = 128;
constexpr int kParallelDepth = 2;

struct Shape {
    size_t leaf;
    size_t levels;
};

inline Shape shape_for(size_t n) {
    size_t leaf = n, levels = 0;
    while (leaf > kLeafThreshold && leaf % 2 == 0) {
        leaf /= 2;
        levels++;
    }
    return {leaf, levels};
}

inline size_t block_index(size_t i, size_t j, size_t size, size_t leaf) {
    size_t base = 0;
    while (size != leaf) {
        const size_t half = size / 2;
        base += (2 * (i / half) + j / half) * half * half;
        i %= half;
        j %= half;
        size = half;
    }
    return base + i * size + j;
}

inline void to_blocks(const double* a, double* blocks, size_t n, size_t leaf, int threads) {
#pragma omp parallel for num_threads(threads) if (threads > 1)
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j += leaf)
            std::copy(a + i * n + j, a + i * n + j + leaf, blocks + block_index(i, j, n, leaf));
}

inline void from_blocks(const double* blocks, double* c, size_t n, size_t leaf, int threads) {
#pragma omp parallel for num_threads(threads) if (threads > 1)
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j += leaf)
            std::copy(blocks + block_index(i, j, n, leaf), blocks + block_index(i, j, n, leaf) + leaf, c + i * n + j);
}

inline size_t scratch_size(size_t n, size_t leaf) {
    size_t total = 0;
    while (n > leaf) {
        n /= 2;
        total += 3 * n * n;
    }
    return total;
}

inline void add(const double* x, const double* y, double* z, size_t len) {
    for (size_t i = 0; i < len; i++) z[i] = x[i] + y[i];
}
inline void sub(const double* x, const double* y, double* z, size_t len) {
    for (size_t i = 0; i < len; i++) z[i] = x[i] - y[i];
}
inline void add_to(double* z, const double* x, size_t len) {
    for (size_t i = 0; i < len; i++) z[i] += x[i];
}
inline void sub_from(double* z, const double* x, size_t len) {
    for (size_t i = 0; i < len; i++) z[i] -= x[i];
}

inline void recurse(const double* a, const double* b, double* c, size_t n, size_t leaf, double* scratch) {
    if (n == leaf) {
        classic(a, b, c, n);
        return;
    }
    const size_t h = n / 2, q = h * h;
    const double *a11 = a, *a12 = a + q, *a21 = a + 2 * q, *a22 = a + 3 * q;
    const double *b11 = b, *b12 = b + q, *b21 = b + 2 * q, *b22 = b + 3 * q;
    double *c11 = c, *c12 = c + q, *c21 = c + 2 * q, *c22 = c + 3 * q;
    double *t1 = scratch, *t2 = scratch + q, *m = scratch + 2 * q, *deeper = scratch + 3 * q;

    add(a11, a22, t1, q);
    add(b11, b22, t2, q);
    recurse(t1, t2, c11, h, leaf, deeper);

    add(a21, a22, t1, q);
    recurse(t1, b11, c21, h, leaf, deeper);

    sub(b12, b22, t2, q);
    recurse(a11, t2, c12, h, leaf, deeper);

    sub(c11, c21, c22, q);
    add_to(c22, c12, q);

    sub(b21, b11, t2, q);
    recurse(a22, t2, m, h, leaf, deeper);
    add_to(c11, m, q);
    add_to(c21, m, q);

    add(a11, a12, t1, q);
    recurse(t1, b22, m, h, leaf, deeper);
    sub_from(c11, m, q);
    add_to(c12, m, q);

    sub(a21, a11, t1, q);
    add(b11, b12, t2, q);
    recurse(t1, t2, m, h, leaf, deeper);
    add_to(c22, m, q);

    sub(a12, a22, t1, q);
    add(b21, b22, t2, q);
    recurse(t1, t2, m, h, leaf, deeper);
    add_to(c11, m, q);
}

inline void strassen(const double* a, const double* b, double* c, size_t n) {
    const Shape s = shape_for(n);
    Matrix ab(n * n), bb(n * n), res(n * n), scratch(scratch_size(n, s.leaf));
    to_blocks(a, ab.data(), n, s.leaf, 1);
    to_blocks(b, bb.data(), n, s.leaf, 1);
    recurse(ab.data(), bb.data(), res.data(), n, s.leaf, scratch.data());
    from_blocks(res.data(), c, n, s.leaf, 1);
}

inline void recurse_parallel(const double* a, const double* b, double* c, size_t n, size_t leaf, int depth) {
    if (n == leaf) {
        classic(a, b, c, n);
        return;
    }
    if (depth >= kParallelDepth) {
        Matrix scratch(scratch_size(n, leaf));
        recurse(a, b, c, n, leaf, scratch.data());
        return;
    }
    const size_t h = n / 2, q = h * h;
    const double *a11 = a, *a12 = a + q, *a21 = a + 2 * q, *a22 = a + 3 * q;
    const double *b11 = b, *b12 = b + q, *b21 = b + 2 * q, *b22 = b + 3 * q;
    Matrix product[7];
    for (auto& p : product) p.resize(q);

    auto launch = [&](int index, const double* left_x, const double* left_y, bool left_minus,
                      const double* right_x, const double* right_y, bool right_minus) {
#pragma omp task firstprivate(index, left_x, left_y, left_minus, right_x, right_y, right_minus) shared(product)
        {
            Matrix left, right;
            const double* l = left_x;
            const double* r = right_x;
            if (left_y) {
                left.resize(q);
                left_minus ? sub(left_x, left_y, left.data(), q) : add(left_x, left_y, left.data(), q);
                l = left.data();
            }
            if (right_y) {
                right.resize(q);
                right_minus ? sub(right_x, right_y, right.data(), q) : add(right_x, right_y, right.data(), q);
                r = right.data();
            }
            recurse_parallel(l, r, product[index].data(), h, leaf, depth + 1);
        }
    };

    launch(0, a11, a22, false, b11, b22, false);
    launch(1, a21, a22, false, b11, nullptr, false);
    launch(2, a11, nullptr, false, b12, b22, true);
    launch(3, a22, nullptr, false, b21, b11, true);
    launch(4, a11, a12, false, b22, nullptr, false);
    launch(5, a21, a11, true, b11, b12, false);
    launch(6, a12, a22, true, b21, b22, false);
#pragma omp taskwait

    const double *m1 = product[0].data(), *m2 = product[1].data(), *m3 = product[2].data(), *m4 = product[3].data();
    const double *m5 = product[4].data(), *m6 = product[5].data(), *m7 = product[6].data();
    double *c11 = c, *c12 = c + q, *c21 = c + 2 * q, *c22 = c + 3 * q;
#pragma omp taskloop grainsize(8192) if (depth == 0)
    for (size_t i = 0; i < q; i++) {
        c11[i] = m1[i] + m4[i] - m5[i] + m7[i];
        c12[i] = m3[i] + m5[i];
        c21[i] = m2[i] + m4[i];
        c22[i] = m1[i] - m2[i] + m3[i] + m6[i];
    }
}

inline void strassen_omp(const double* a, const double* b, double* c, size_t n, int threads) {
    const Shape s = shape_for(n);
    Matrix ab(n * n), bb(n * n), res(n * n);
    to_blocks(a, ab.data(), n, s.leaf, threads);
    to_blocks(b, bb.data(), n, s.leaf, threads);
#pragma omp parallel num_threads(threads)
#pragma omp single
    recurse_parallel(ab.data(), bb.data(), res.data(), n, s.leaf, 0);
    from_blocks(res.data(), c, n, s.leaf, threads);
}

inline void classic_omp(const double* a, const double* b, double* c, size_t n, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t i = 0; i < n; i++) {
        double* crow = c + i * n;
        std::fill(crow, crow + n, 0.0);
        for (size_t k = 0; k < n; k++) {
            const double aik = a[i * n + k];
            const double* brow = b + k * n;
            for (size_t j = 0; j < n; j++) crow[j] += aik * brow[j];
        }
    }
}

}
