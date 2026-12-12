#!/bin/sh
#PBS -N lab4_profile
#PBS -l select=1:ncpus=10:mpiprocs=10:mem=8gb
#PBS -l walltime=00:05:00
#PBS -j oe

cd $PBS_O_WORKDIR
mpirun -np 10 ./lab4_prof 100 100 100
