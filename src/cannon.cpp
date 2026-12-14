#include <mpi.h>

#include <cstdio>
#include <cstdlib>

#include "matrix.hpp"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int p;
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    int q = (int)round(sqrt(p));
    if (q * q != p) {
        fprintf(stderr, "p must be a perfect square\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // решётка q x q, замкнутая по краям
    int dims[2] = {q, q}, periods[2] = {1, 1};
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    int rank, coords[2];
    MPI_Comm_rank(grid, &rank);
    MPI_Cart_coords(grid, rank, 2, coords);
    int row = coords[0], col = coords[1];

    for (int arg = 1; arg < argc; arg++) {
        int n = atoi(argv[arg]);
        if (n % q != 0) continue;
        int m = n / q;

        // полные A, B нужны только чтобы нарезать блоки, вне замера
        vector<double> A = rand_matrix(n, 1), B = rand_matrix(n, 2);
        vector<double> a0(m * m), b0(m * m), right(m * m, 0.0);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++) {
                a0[i * m + j] = A[(row * m + i) * n + col * m + j];
                b0[i * m + j] = B[(row * m + i) * n + col * m + j];
            }
        for (int i = 0; i < m; i++)
            for (int k = 0; k < n; k++)
                for (int j = 0; j < m; j++)
                    right[i * m + j] += A[(row * m + i) * n + k] * B[k * n + col * m + j];

        int reps = n <= 500 ? 20 : 10;
        double best = 1e18;
        for (int r = 0; r < reps; r++) {
            vector<double> a = a0, b = b0, c(m * m, 0.0);
            int from, to;
            MPI_Barrier(grid);
            double start = MPI_Wtime();

            // начальный сдвиг: A влево на row, B вверх на col
            MPI_Cart_shift(grid, 1, -row, &from, &to);
            MPI_Sendrecv_replace(a.data(), m * m, MPI_DOUBLE, to, 0, from, 0, grid, MPI_STATUS_IGNORE);
            MPI_Cart_shift(grid, 0, -col, &from, &to);
            MPI_Sendrecv_replace(b.data(), m * m, MPI_DOUBLE, to, 0, from, 0, grid, MPI_STATUS_IGNORE);

            // q шагов: умножить свои блоки, сдвинуть A влево, B вверх
            for (int step = 0; step < q; step++) {
                for (int i = 0; i < m; i++)
                    for (int k = 0; k < m; k++) {
                        double aik = a[i * m + k];
                        for (int j = 0; j < m; j++)
                            c[i * m + j] += aik * b[k * m + j];
                    }
                if (step + 1 < q) {
                    MPI_Cart_shift(grid, 1, -1, &from, &to);
                    MPI_Sendrecv_replace(a.data(), m * m, MPI_DOUBLE, to, 0, from, 0, grid, MPI_STATUS_IGNORE);
                    MPI_Cart_shift(grid, 0, -1, &from, &to);
                    MPI_Sendrecv_replace(b.data(), m * m, MPI_DOUBLE, to, 0, from, 0, grid, MPI_STATUS_IGNORE);
                }
            }

            // время работы = самый медленный процесс
            double ms = (MPI_Wtime() - start) * 1000, slowest;
            MPI_Reduce(&ms, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, grid);
            if (rank == 0) best = min(best, slowest);
            if (r == 0 && max_diff(c, right) > 1e-9 * n) {
                fprintf(stderr, "wrong result: n=%d p=%d rank=%d\n", n, p, rank);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        if (rank == 0) printf("cannon,%d,%d,%.3f\n", p, n, best);
    }
    MPI_Finalize();
}
