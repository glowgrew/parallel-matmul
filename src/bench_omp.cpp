#include <functional>
#include <string>

#include "strassen.hpp"

using namespace mm;

struct Algorithm {
    std::string name;
    bool parallel;
    std::function<void(const Matrix&, const Matrix&, Matrix&, size_t, int)> run;
};

int main(int argc, char** argv) {
    std::vector<size_t> sizes;
    std::vector<int> thread_counts = {1, 2, 4, 6, 8};
    for (int i = 1; i < argc; i++) sizes.push_back(std::strtoull(argv[i], nullptr, 10));

    const std::vector<Algorithm> algorithms = {
        {"classic", false, [](auto& a, auto& b, auto& c, size_t n, int) { classic(a.data(), b.data(), c.data(), n); }},
        {"strassen", false, [](auto& a, auto& b, auto& c, size_t n, int) { strassen(a.data(), b.data(), c.data(), n); }},
        {"classic_omp", true, [](auto& a, auto& b, auto& c, size_t n, int t) { classic_omp(a.data(), b.data(), c.data(), n, t); }},
        {"strassen_omp", true, [](auto& a, auto& b, auto& c, size_t n, int t) { strassen_omp(a.data(), b.data(), c.data(), n, t); }},
    };

    std::printf("algo,n,p,time_s,comm_s,abs_diff,rel_diff,oversubscribed\n");
    for (size_t n : sizes) {
        const Matrix a = random_matrix(n, 1), b = random_matrix(n, 2);
        Matrix reference(n * n), c(n * n);
        classic(a.data(), b.data(), reference.data(), n);
        for (const auto& algorithm : algorithms) {
            for (int threads : algorithm.parallel ? thread_counts : std::vector<int>{1}) {
                algorithm.run(a, b, c, n, threads);
                const Difference d = compare(c.data(), reference.data(), n * n);
                require_correct(algorithm.name.c_str(), n, d);
                std::vector<double> times;
                for (int r = 0; r < repetitions_for(n); r++) {
                    const double start = now_seconds();
                    algorithm.run(a, b, c, n, threads);
                    times.push_back(now_seconds() - start);
                }
                std::printf("%s,%zu,%d,%.6f,0,%.3e,%.3e,0\n", algorithm.name.c_str(), n, threads, median(times), d.absolute, d.relative);
                std::fflush(stdout);
            }
        }
    }
}
