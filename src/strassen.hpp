#pragma once
#include "matrix.hpp"

vector<double> add(const vector<double>& x, const vector<double>& y) {
    vector<double> z(x.size());
    for (size_t i = 0; i < x.size(); i++) z[i] = x[i] + y[i];
    return z;
}

vector<double> sub(const vector<double>& x, const vector<double>& y) {
    vector<double> z(x.size());
    for (size_t i = 0; i < x.size(); i++) z[i] = x[i] - y[i];
    return z;
}

vector<double> quarter(const vector<double>& a, int n, int bi, int bj) {
    int h = n / 2;
    vector<double> q(h * h);
    for (int i = 0; i < h; i++)
        for (int j = 0; j < h; j++)
            q[i * h + j] = a[(bi * h + i) * n + bj * h + j];
    return q;
}

vector<double> join(const vector<double>& c11, const vector<double>& c12,
                    const vector<double>& c21, const vector<double>& c22, int h) {
    int n = 2 * h;
    vector<double> c(n * n);
    for (int i = 0; i < h; i++)
        for (int j = 0; j < h; j++) {
            c[i * n + j] = c11[i * h + j];
            c[i * n + h + j] = c12[i * h + j];
            c[(h + i) * n + j] = c21[i * h + j];
            c[(h + i) * n + h + j] = c22[i * h + j];
        }
    return c;
}

vector<double> strassen(const vector<double>& a, const vector<double>& b, int n, int leaf, bool parallel = false) {
    if (n <= leaf) {
        vector<double> c(n * n);
        classic(a, b, c, n);
        return c;
    }
    int h = n / 2;
    vector<double> a11 = quarter(a, n, 0, 0), a12 = quarter(a, n, 0, 1);
    vector<double> a21 = quarter(a, n, 1, 0), a22 = quarter(a, n, 1, 1);
    vector<double> b11 = quarter(b, n, 0, 0), b12 = quarter(b, n, 0, 1);
    vector<double> b21 = quarter(b, n, 1, 0), b22 = quarter(b, n, 1, 1);
    vector<double> m1, m2, m3, m4, m5, m6, m7;

#pragma omp task default(shared) if (parallel)
    m1 = strassen(add(a11, a22), add(b11, b22), h, leaf);
#pragma omp task default(shared) if (parallel)
    m2 = strassen(add(a21, a22), b11, h, leaf);
#pragma omp task default(shared) if (parallel)
    m3 = strassen(a11, sub(b12, b22), h, leaf);
#pragma omp task default(shared) if (parallel)
    m4 = strassen(a22, sub(b21, b11), h, leaf);
#pragma omp task default(shared) if (parallel)
    m5 = strassen(add(a11, a12), b22, h, leaf);
#pragma omp task default(shared) if (parallel)
    m6 = strassen(sub(a21, a11), add(b11, b12), h, leaf);
#pragma omp task default(shared) if (parallel)
    m7 = strassen(sub(a12, a22), add(b21, b22), h, leaf);
#pragma omp taskwait

    return join(add(sub(add(m1, m4), m5), m7), add(m3, m5),
                add(m2, m4), add(add(sub(m1, m2), m3), m6), h);
}

void classic_omp(const vector<double>& a, const vector<double>& b, vector<double>& c, int n, int threads) {
#pragma omp parallel for num_threads(threads)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) c[i * n + j] = 0;
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++)
                c[i * n + j] += aik * b[k * n + j];
        }
    }
}

void strassen_omp(const vector<double>& a, const vector<double>& b, vector<double>& c, int n, int leaf, int threads) {
#pragma omp parallel num_threads(threads)
#pragma omp single
    c = strassen(a, b, n, leaf, true);
}
