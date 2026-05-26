#!/bin/bash
#SBATCH --job-name=hmdb_3d_interplane_concat_fusion_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60GB
#SBATCH --time=120:00:00
#SBATCH --constraint="a40|a100|l40|l40s|h200nvl|rtx6000pro"
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/hmdb_3d_interplane_concat_fusion_train_%j.out
#SBATCH --partition=main,students

set -euo pipefail

export CONFIG_TO_USE=configs/trokens/hmdb51/3d_hod_depth_fusion/hmdb_3d_interplane_concat_fusion.yaml
export DATASET=HMDB51
export EXP_NAME=hmdb_3d_interplane_concat_fusion_5way_1shot
export K_SHOT=1

exec bash /home/s3758869/trokens-depth/scripts/hmdb/train_trokens.sh
