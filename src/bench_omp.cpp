#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "strassen.hpp"

int main(int argc, char** argv) {
    int leaf = 128;
    int threads[] = {1, 2, 4, 6, 8};
    printf("algo,p,n,ms\n");
    for (int arg = 1; arg < argc; arg++) {
        int n = atoi(argv[arg]);
        vector<double> a = rand_matrix(n, 1), b = rand_matrix(n, 2);
        vector<double> right(n * n), c(n * n);
        classic(a, b, right, n);
        int reps = n <= 500 ? 20 : 5;

        auto run = [&](const char* name, int p, auto multiply) {
            double best = 1e18;
            for (int r = 0; r < reps; r++) {
                auto start = chrono::steady_clock::now();
                multiply();
                double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
                best = min(best, ms);
            }
            if (max_diff(c, right) > 1e-9 * n) {
                fprintf(stderr, "wrong result: %s p=%d n=%d\n", name, p, n);
                exit(1);
            }
            printf("%s,%d,%d,%.3f\n", name, p, n, best);
        };

        run("classic", 1, [&] { classic(a, b, c, n); });
        run("strassen", 1, [&] { c = strassen(a, b, n, leaf); });
        for (int t : threads) {
            run("classic_omp", t, [&] { classic_omp(a, b, c, n, t); });
            run("strassen_omp", t, [&] { strassen_omp(a, b, c, n, leaf, t); });
        }
        fprintf(stderr, "n = %d done\n", n);
    }
}
