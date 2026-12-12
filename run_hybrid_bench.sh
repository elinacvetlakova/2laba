#!/bin/sh
# Скрипт для замеров гибридной версии (MPI + OpenMP)
# Запрашиваем 10 ядер, распределяем как 5 MPI-процессов по 2 потока OpenMP

#PBS -N lab4_hybrid_bench
#PBS -l select=1:ncpus=10:mpiprocs=5:mem=24gb
#PBS -l walltime=00:40:00
#PBS -j oe

cd $PBS_O_WORKDIR

# Задаем 2 потока OpenMP на каждый MPI-процесс
export OMP_NUM_THREADS=2

# Прогоняем тесты для 1, 2 и 5 MPI-процессов
# (всегда с 2 потоками OpenMP, чтобы всего было 2, 4 и 10 ядер)
for NP in 1 2 5; do
    echo "===== HYBRID: np=$NP, threads=2 (Всего ядер: $((NP*2))) ====="
    mpirun -np $NP ./lab4_hybrid 500 500 500
    echo
done