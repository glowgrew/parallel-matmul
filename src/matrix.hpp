#pragma once
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using namespace std;

vector<double> rand_matrix(int n, int seed) {
    mt19937 rnd(seed);
    uniform_real_distribution<double> dist(-1.0, 1.0);
    vector<double> m(n * n);
    for (double& x : m) x = dist(rnd);
    return m;
}

// порядок i-k-j: внутренний цикл идёт по строкам B и C подряд (кэш)
void classic(const vector<double>& a, const vector<double>& b, vector<double>& c, int n) {
    fill(c.begin(), c.end(), 0.0);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++)
                c[i * n + j] += aik * b[k * n + j];
        }
}

double max_diff(const vector<double>& x, const vector<double>& y) {
    double mx = 0;
    for (size_t i = 0; i < x.size(); i++)
        mx = max(mx, fabs(x[i] - y[i]));
    return mx;
}
