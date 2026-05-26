#!/bin/bash
#SBATCH --job-name=hmdb_self_attention_w_pe_w_ffn_3shot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=30GB
#SBATCH --time=40:00:00
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/hmdb_self_attention_w_pe_w_ffn_3shot_%j.out
#SBATCH --partition=main,dmb,students,main-gpu
#SBATCH --constraint="a40|a100|l40|l40s|h200nvl|rtx6000pro"


set -euo pipefail

export CONFIG_TO_USE=configs/trokens/hmdb51/fusion_ablation/self_attention/self_attention_w_pe_w_ffn.yaml
export DATASET=HMDB51
export EXP_NAME=hmdb_self_attention_w_pe_w_ffn_5way_3shot
export K_SHOT=3

exec bash /home/s3758869/trokens-depth/scripts/hmdb/train_trokens.sh
