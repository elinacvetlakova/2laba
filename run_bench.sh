#!/bin/bash
# run_bench.sh 
PROG=./lab4_1d
GRID="500 500 500"
OUT=results.csv

echo "procs,iterations,time_sec,max_error" > $OUT
for p in 1 2 4 8 10; do
    echo "=== np=$p ==="
    OUT_TXT=$(mpirun -np $p $PROG $GRID 2>&1)
    echo "$OUT_TXT"
    ITER=$(echo "$OUT_TXT" | grep "Iterations:" | awk '{print $2}')
    TIME=$(echo "$OUT_TXT" | grep "Time:"       | awk '{print $2}')
    ERR=$(echo  "$OUT_TXT" | grep "Max error:"  | awk '{print $3}')
    echo "$p,$ITER,$TIME,$ERR" >> $OUT
done
echo "Результаты в $OUT"