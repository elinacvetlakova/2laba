#!/bin/bash
# run_mpe.sh 
PROG=./lab4_1d
GRID="100 100 100"

rm -f MPI_*.clog2 MPI_*.slog2
mpirun -np 16 -mpe=mpilog $PROG $GRID

for f in MPI_*.clog2; do
    [ -f "$f" ] || continue
    clog2TOslog2 "$f"
done

echo "Готово. Откройте в Jumpshot:"
ls MPI_*.slog2 2>/dev/null || echo "  (файлы .slog2 не найдены — проверьте, что MPE установлен)"