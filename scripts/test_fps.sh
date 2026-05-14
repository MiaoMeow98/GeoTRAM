#!/bin/bash
#SBATCH --job-name=fps_test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/fps_test_%j.out
#SBATCH --partition=main,students

set -euo pipefail

source /home/s3758869/miniconda3/etc/profile.d/conda.sh
conda activate trokens

cd /home/s3758869/trokens-depth

CONFIG_SOURCE="${1:-./configs/trokens/hmdb51}"
python tools/benchmark_fps.py --config_dir "${CONFIG_SOURCE}"
