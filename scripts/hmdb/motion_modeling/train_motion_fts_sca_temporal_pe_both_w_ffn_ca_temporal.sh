#!/bin/bash
#SBATCH --job-name=hmdb_motion_fts_sca_t_pe_both_ca_t
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60GB
#SBATCH --time=120:00:00
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/hmdb_motion_fts_sca_t_pe_both_ca_t_%j.out
#SBATCH --partition=main,students,main-gpu
#SBATCH --constraint="a40|a100|l40|l40s|h200nvl|rtx6000pro"

set -euo pipefail

export CONFIG_TO_USE=configs/trokens/hmdb51/motion_features/hmdb_3d_motion_fts_sca_temporal_pe_both_w_ffn_ca_temporal.yaml
export DATASET=HMDB51
export EXP_NAME=hmdb_3d_motion_fts_sca_temporal_pe_both_fixed_w_ffn_ca_temporal_5way_1shot
export K_SHOT=1
export LOG_PERIOD=10

exec bash /home/s3758869/trokens-depth/scripts/hmdb/train_trokens.sh
