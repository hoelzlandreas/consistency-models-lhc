#!/bin/bash
# Example PBS script for resuming / sampling from a trained run directory.
#PBS -q gpu
#PBS -l nodes=1:ppn=1:gpus=1
#PBS -l walltime=40:00:00

if [ -n "$PBS_GPUFILE" ]; then
    export CUDA_VISIBLE_DEVICES=$(sed 's/.*-gpu//' "$PBS_GPUFILE")
fi

# Activate your Python / Conda environment
# source venv/bin/activate

cd "${PBS_O_WORKDIR:-.}"

python run_Zn.py --warm_start_path="./runs/example_run" --train=False --sample=True --plot=True
