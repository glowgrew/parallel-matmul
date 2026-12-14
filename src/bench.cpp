#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "strassen.hpp"

int main(int argc, char** argv) {
    int leaf = 128;
    printf("algo,p,n,ms\n");
    for (int arg = 1; arg < argc; arg++) {
        int n = atoi(argv[arg]);
        vector<double> a = rand_matrix(n, 1), b = rand_matrix(n, 2);
        vector<double> right(n * n), c(n * n);
        classic(a, b, right, n);
        int reps = n <= 500 ? 20 : 10;

        // минимум из повторов; результат сверяется с эталоном
        auto run = [&](const char* name, auto multiply) {
            double best = 1e18;
            for (int r = 0; r < reps; r++) {
                auto start = chrono::steady_clock::now();
                multiply();
                double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
                best = min(best, ms);
            }
            if (max_diff(c, right) > 1e-9 * n) {
                fprintf(stderr, "wrong result: %s n=%d\n", name, n);
                exit(1);
            }
            printf("%s,1,%d,%.3f\n", name, n, best);
        };

        run("classic", [&] { classic(a, b, c, n); });
        run("strassen", [&] { c = strassen(a, b, n, leaf); });
        fprintf(stderr, "n = %d done\n", n);
    }
}
