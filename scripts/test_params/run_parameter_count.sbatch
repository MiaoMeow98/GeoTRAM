#!/bin/bash
#SBATCH --job-name=geotram_param_count
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --constraint="a40|a100|l40|l40s|h200nvl|rtx6000pro"
#SBATCH --output=/home/s3758869/GeoTRAM/scripts/slurm_outputs/geotram_param_count_%j.out
#SBATCH --partition=main,students

set -euo pipefail

source /home/s3758869/miniconda3/etc/profile.d/conda.sh
conda activate trokens

cd /home/s3758869/GeoTRAM

export TORCH_HOME=${TORCH_HOME:-/home/s3758869/models}

python scripts/test_params/count_parameters.py "$@"
