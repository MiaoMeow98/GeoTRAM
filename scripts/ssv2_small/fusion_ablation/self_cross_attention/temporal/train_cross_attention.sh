#!/bin/bash
#SBATCH --job-name=ssv2small_self_attention_temporal_cross_attention_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=40:00:00
#SBATCH --mem=60GB
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/ssv2small_self_attention_temporal_cross_attention_train_%j.out
#SBATCH --partition=main,dmb,students,main-gpu

set -euo pipefail

export CONFIG_TO_USE=configs/trokens/ssv2_small/fusion_ablation/self_cross_attention/self_cross_attention_temporal.yaml
export EXP_NAME=ssv2small_self_attention_temporal_cross_attention_5way_1shot

exec bash /home/s3758869/trokens-depth/scripts/ssv2_small/train_trokens.sh
