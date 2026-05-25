#!/bin/bash
#SBATCH --job-name=ssv2small_self_attention_w_pe_w_ffn_3shot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=40:00:00
#SBATCH --mem=60GB
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/ssv2small_self_attention_w_pe_w_ffn_3shot_%j.out
#SBATCH --partition=dmb,tfe-gpu,tfe,smm
#SBATCH --constraint="rtx6000pro|h200nvl"

set -euo pipefail

export CONFIG_TO_USE=configs/trokens/ssv2_small/fusion_ablation/self_attention/self_attention_w_pe_w_ffn.yaml
export DATASET=Ssv2
export EXP_NAME=ssv2small_self_attention_w_fixed_pe_w_ffn_5way_3shot
export K_SHOT=3

exec bash /home/s3758869/trokens-depth/scripts/ssv2_small/train_trokens.sh
