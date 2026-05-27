#!/bin/bash
#SBATCH --job-name=hmdb_self_cross_temporal_w_ffn_3shot_actual_run
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=40:00:00
#SBATCH --mem=60GB
#SBATCH --partition=main,dmb,students,main-gpu
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/hmdb_self_cross_temporal_w_ffn_3shot_actual_run_%j.out
#SBATCH --constraint="rtx6000pro|h200nvl"

set -euo pipefail

export CONFIG_TO_USE=configs/trokens/hmdb51/fusion_ablation/self_cross_attention/self_cross_attention_temporal_w_ffn.yaml
export DATASET=HMDB51
export EXP_NAME=hmdb_self_cross_attention_temporal_w_ffn_5way_3shot_actual_run
export K_SHOT=3

exec bash /home/s3758869/trokens-depth/scripts/hmdb/train_trokens.sh
