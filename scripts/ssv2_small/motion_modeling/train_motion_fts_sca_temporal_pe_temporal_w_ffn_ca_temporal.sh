#!/bin/bash
#SBATCH --job-name=ssv2small_motion_fts_sca_t_pe_t_ca_t
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60GB
#SBATCH --time=80:00:00
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/ssv2small_motion_fts_sca_t_pe_t_ca_t_%j.out
#SBATCH --partition=dmb,tfe-gpu,tfe,smm
#SBATCH --constraint="rtx6000pro|h200nvl"

set -euo pipefail

export CONFIG_TO_USE=configs/trokens/ssv2_small/motion_features/ssv2small_3d_motion_fts_sca_temporal_pe_temporal_w_ffn_ca_temporal.yaml
export DATASET=Ssv2
export EXP_NAME=ssv2small_3d_motion_fts_sca_temporal_pe_temporal_fixed_w_ffn_ca_temporal_5way_5shot
export K_SHOT=5
export LOG_PERIOD=10

exec bash /home/s3758869/trokens-depth/scripts/ssv2_small/train_trokens.sh
