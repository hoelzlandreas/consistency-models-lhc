#!/bin/bash
# Example PBS script for requesting an interactive GPU session.
#PBS -q gpu
#PBS -l nodes=1:ppn=1:gpus=1
#PBS -l walltime=3:00:00
#PBS -o output.txt
#PBS -e error.txt

if [ -n "$PBS_GPUFILE" ]; then
    export CUDA_VISIBLE_DEVICES=$(sed 's/.*-gpu//' "$PBS_GPUFILE")
fi
