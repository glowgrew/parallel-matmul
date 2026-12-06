#include <mpi.h>

#include "common.hpp"

using namespace mm;

constexpr int kHardwareCores = 8;

struct Grid {
    MPI_Comm comm;
    int q;
    int row;
    int col;
};

Grid make_grid(int ranks) {
    const int q = static_cast<int>(std::lround(std::sqrt(static_cast<double>(ranks))));
    int dims[2] = {q, q}, periods[2] = {1, 1};
    Grid g{MPI_COMM_NULL, q, 0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &g.comm);
    int coords[2];
    int rank;
    MPI_Comm_rank(g.comm, &rank);
    MPI_Cart_coords(g.comm, rank, 2, coords);
    g.row = coords[0];
    g.col = coords[1];
    return g;
}

double shift(const Grid& g, Matrix& block, int dimension, int displacement) {
    if (displacement % g.q == 0) return 0.0;
    int source, destination;
    MPI_Cart_shift(g.comm, dimension, displacement, &source, &destination);
    const double start = now_seconds();
    MPI_Sendrecv_replace(block.data(), static_cast<int>(block.size()), MPI_DOUBLE, destination, 0, source, 0, g.comm, MPI_STATUS_IGNORE);
    return now_seconds() - start;
}

Matrix local_block(const Grid& g, size_t b, uint64_t seed) {
    Matrix m(b * b);
    for (size_t i = 0; i < b; i++)
        for (size_t j = 0; j < b; j++) m[i * b + j] = generate(g.row * b + i, g.col * b + j, seed);
    return m;
}

double cannon(const Grid& g, Matrix a, Matrix b, Matrix& c, size_t block, double& communication) {
    std::fill(c.begin(), c.end(), 0.0);
    communication = 0.0;
    communication += shift(g, a, 1, -g.row);
    communication += shift(g, b, 0, -g.col);
    for (int step = 0; step < g.q; step++) {
        classic_accumulate(a.data(), b.data(), c.data(), block);
        if (step + 1 < g.q) {
            communication += shift(g, a, 1, -1);
            communication += shift(g, b, 0, -1);
        }
    }
    return communication;
}

Matrix gather_result(const Grid& g, const Matrix& c, size_t n, size_t block, int rank) {
    Matrix all(rank == 0 ? static_cast<size_t>(g.q) * g.q * block * block : 0);
    MPI_Gather(c.data(), static_cast<int>(block * block), MPI_DOUBLE, all.data(), static_cast<int>(block * block), MPI_DOUBLE, 0, g.comm);
    Matrix full;
    if (rank == 0) {
        full.resize(n * n);
        for (int r = 0; r < g.q * g.q; r++) {
            int coords[2];
            MPI_Cart_coords(g.comm, r, 2, coords);
            for (size_t i = 0; i < block; i++)
                for (size_t j = 0; j < block; j++)
                    full[(coords[0] * block + i) * n + coords[1] * block + j] = all[r * block * block + i * block + j];
        }
    }
    return full;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world_rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int q = static_cast<int>(std::lround(std::sqrt(static_cast<double>(ranks))));
    if (q * q != ranks) {
        if (world_rank == 0) std::fprintf(stderr, "ranks must be a perfect square, got %d\n", ranks);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const Grid g = make_grid(ranks);
    int rank;
    MPI_Comm_rank(g.comm, &rank);
    if (rank == 0 && getenv("CANNON_HEADER")) std::printf("algo,n,p,time_s,comm_s,abs_diff,rel_diff,oversubscribed\n");

    for (int i = 1; i < argc; i++) {
        const size_t n = std::strtoull(argv[i], nullptr, 10);
        if (n % q != 0) {
            if (rank == 0) std::fprintf(stderr, "skip n=%zu: not divisible by q=%d\n", n, q);
            continue;
        }
        const size_t block = n / q;
        const Matrix a = local_block(g, block, 1), b = local_block(g, block, 2);
        Matrix c(block * block);
        double communication;

        cannon(g, a, b, c, block, communication);
        const Matrix full = gather_result(g, c, n, block, rank);
        Difference d{0, 0};
        if (rank == 0) {
            const Matrix fa = random_matrix(n, 1), fb = random_matrix(n, 2);
            Matrix reference(n * n);
            classic(fa.data(), fb.data(), reference.data(), n);
            d = compare(full.data(), reference.data(), n * n);
            require_correct("cannon", n, d);
        }

        std::vector<double> totals, comms;
        for (int r = 0; r < repetitions_for(n); r++) {
            MPI_Barrier(g.comm);
            const double start = now_seconds();
            cannon(g, a, b, c, block, communication);
            double local[2] = {now_seconds() - start, communication}, worst[2];
            MPI_Reduce(local, worst, 2, MPI_DOUBLE, MPI_MAX, 0, g.comm);
            if (rank == 0) {
                totals.push_back(worst[0]);
                comms.push_back(worst[1]);
            }
        }
        if (rank == 0) {
            std::printf("cannon,%zu,%d,%.6f,%.6f,%.3e,%.3e,%d\n", n, ranks, median(totals), median(comms), d.absolute, d.relative, ranks > kHardwareCores ? 1 : 0);
            std::fflush(stdout);
        }
    }
    MPI_Finalize();
}
