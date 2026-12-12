

CXX = mpicxx
CXXFLAGS = -O3 -std=c++17 -Wall
OMPFLAGS = -fopenmp

# Названия итоговых файлов
MPI_BIN = lab4_1d
HYBRID_BIN = lab4_hybrid
PROF_BIN = lab4_prof

# Исходники
MPI_SRC = lab4_jacobi_1d_z.cpp
HYBRID_SRC = lab4_hybrid.cpp

all: $(MPI_BIN) $(HYBRID_BIN)

# Сборка чистой MPI-версии
$(MPI_BIN): $(MPI_SRC)
	$(CXX) $(CXXFLAGS) $(MPI_SRC) -o $(MPI_BIN)

# Сборка гибридной версии (MPI + OpenMP)
$(HYBRID_BIN): $(HYBRID_SRC)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(HYBRID_SRC) -o $(HYBRID_BIN)

# Сборка версии для профилирования (через MPE)
prof: $(MPI_SRC)
	mpecc -mpicxx -mpilog -o $(PROF_BIN) $(MPI_SRC)



bench-mpi: $(MPI_BIN)
	qsub run_bench.sh

bench-hybrid: $(HYBRID_BIN)
	qsub run_hybrid_bench.sh

profile: prof
	qsub run_prof.sh

.PHONY: all clean prof bench-mpi bench-hybrid profile