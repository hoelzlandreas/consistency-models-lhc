#!/bin/bash
# Example PBS cluster job script for training / sampling on a GPU node.
#PBS -l walltime=30:00:00
#PBS -l nodes=1:ppn=1:gpus=1
#PBS -q gpu

# Activate your Python / Conda environment
# module load cuda/12.1
# source activate <your-conda-env>

if [ -n "$PBS_GPUFILE" ]; then
    export CUDA_VISIBLE_DEVICES=$(sed 's/.*-gpu//' "$PBS_GPUFILE")
fi

cd "${PBS_O_WORKDIR:-.}"

python run_Zn.py configs/gpu_example.yaml

echo "Job finished."
