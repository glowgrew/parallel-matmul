CXXFLAGS := -std=c++17 -O3 -march=native
LIBOMP := /opt/homebrew/opt/libomp
OMPFLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP)/include -L$(LIBOMP)/lib -lomp -Wl,-rpath,$(LIBOMP)/lib
SIZES := 128 256 512 768 1024 1536 2048
SMOKE_SIZES := 128 256 384 768
GRID_SIZES := 1 4 9 16
BIN := build

all: $(BIN)/bench_omp $(BIN)/cannon

$(BIN)/bench_omp: src/bench_omp.cpp src/strassen.hpp src/common.hpp
	mkdir -p $(BIN)
	clang++ $(CXXFLAGS) $< -o $@ $(OMPFLAGS)

$(BIN)/cannon: src/cannon.cpp src/common.hpp
	mkdir -p $(BIN)
	mpicxx $(CXXFLAGS) $< -o $@

smoke: all
	$(BIN)/bench_omp $(SMOKE_SIZES)
	for p in $(GRID_SIZES); do mpirun --oversubscribe -np $$p $(BIN)/cannon $(SMOKE_SIZES); done

results/omp.csv: $(BIN)/bench_omp
	mkdir -p results
	$(BIN)/bench_omp $(SIZES) > $@

results/cannon.csv: $(BIN)/cannon
	mkdir -p results
	CANNON_HEADER=1 mpirun -np 1 $(BIN)/cannon > $@
	for p in $(GRID_SIZES); do mpirun --oversubscribe -np $$p $(BIN)/cannon $(SIZES) >> $@; done

bench: results/omp.csv results/cannon.csv

clean:
	rm -rf $(BIN)

.PHONY: all smoke bench clean
