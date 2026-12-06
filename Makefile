CXXFLAGS = -std=c++17 -O3 -march=native
LIBOMP = /opt/homebrew/opt/libomp
OMP = -Xpreprocessor -fopenmp -I$(LIBOMP)/include -L$(LIBOMP)/lib -lomp -Wl,-rpath,$(LIBOMP)/lib
SIZES = 256 512 768 1024 1536 2048

all: build/bench_omp build/cannon

build/bench_omp: src/bench_omp.cpp src/strassen.hpp src/matrix.hpp
	mkdir -p build
	clang++ $(CXXFLAGS) src/bench_omp.cpp -o $@ $(OMP)

build/cannon: src/cannon.cpp src/matrix.hpp
	mkdir -p build
	mpicxx $(CXXFLAGS) src/cannon.cpp -o $@

bench: all
	mkdir -p results
	build/bench_omp $(SIZES) > results/omp.csv
	echo algo,p,n,ms > results/cannon.csv
	for p in 1 4 9 16; do mpirun --oversubscribe -np $$p build/cannon $(SIZES) >> results/cannon.csv; done

clean:
	rm -rf build

.PHONY: all bench clean
