CXXFLAGS = -std=c++17 -O3 -march=native
SIZES = 256 512 768 1024 1536 2048

all: build/bench build/cannon

build/bench: src/bench.cpp src/strassen.hpp src/matrix.hpp
	mkdir -p build
	clang++ $(CXXFLAGS) src/bench.cpp -o $@

build/cannon: src/cannon.cpp src/matrix.hpp
	mkdir -p build
	mpicxx $(CXXFLAGS) src/cannon.cpp -o $@

bench: all
	mkdir -p results
	build/bench $(SIZES) > results/serial.csv
	echo algo,p,n,ms > results/cannon.csv
	for p in 1 4 9 16; do mpirun --oversubscribe -np $$p build/cannon $(SIZES) >> results/cannon.csv; done

clean:
	rm -rf build

.PHONY: all bench clean
