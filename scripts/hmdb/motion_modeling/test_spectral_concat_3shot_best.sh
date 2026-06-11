#!/bin/bash
#SBATCH --job-name=hmdb_spectral_concat_3shot_test_best
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60GB
#SBATCH --time=20:00:00
#SBATCH --constraint="a40|a100|l40|l40s|h200nvl|rtx6000pro"
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/hmdb_spectral_concat_3shot_test_best_%j.out
#SBATCH --partition=main,students,main-gpu,dmb

set -euo pipefail

source /home/s3758869/miniconda3/etc/profile.d/conda.sh
conda activate trokens

nvidia-smi

cd /home/s3758869/trokens-depth

export HTTP_PROXY=http://proxy.utwente.nl:3128
export HTTPS_PROXY=http://proxy.utwente.nl:3128
export http_proxy=http://proxy.utwente.nl:3128
export https_proxy=http://proxy.utwente.nl:3128

export WANDB_MODE=offline
export WANDB_SILENT=true
export WANDB_CONSOLE=off
export TQDM_DISABLE=1
export TROKENS_DISABLE_DEPTH_TQDM=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TORCH_HOME=../models

export CONFIG_TO_USE=configs/trokens/hmdb51/motion_features/hmdb_3d_motion_fts_concat_fusion.yaml
export EXP_NAME=3shot
export K_SHOT=3
export N_WAY=5
export NUM_GPUS=1
export NUM_WORKERS=32
export NUM_POINTS_TO_SAMPLE=256
export POINT_INFO_NAME=cotracker3_spectral_fr_32_dinodptsample
export TROKENS_PT_DATA=/home/s3644863/trokens-depth/data_links/hmdb51
export DATA_DIR=/home/s3644863/mml-data/HMDB51
export TRAIN_OUTPUT_DIR=/home/s3758869/trokens-depth/results/$CONFIG_TO_USE/$EXP_NAME
export BEST_CHECKPOINT=$TRAIN_OUTPUT_DIR/checkpoints/checkpoint_best.pyth
export OUTPUT_DIR=$TRAIN_OUTPUT_DIR/test_best_checkpoint
export LOG_PERIOD=100
export MASTER_PORT=$(shuf -i 10000-60000 -n 1)
export WANDB_ID=$(cat /dev/urandom | tr -dc 'a-zA-Z0-9' | fold -w 8 | head -n 1)

if [[ ! -f "$BEST_CHECKPOINT" ]]; then
    echo "Best checkpoint not found: $BEST_CHECKPOINT" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "Evaluating checkpoint: $BEST_CHECKPOINT"

torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
    tools/run_net.py \
        --init_method env:// --new_dist_init \
        --cfg $CONFIG_TO_USE \
        TRAIN.ENABLE False \
        TEST.ENABLE True \
        TEST.CHECKPOINT_FILE_PATH $BEST_CHECKPOINT \
        WANDB.ID $WANDB_ID \
        WANDB.EXP_NAME ${EXP_NAME}_test_best \
        MASTER_PORT $MASTER_PORT \
        OUTPUT_DIR $OUTPUT_DIR \
        LOG_PERIOD $LOG_PERIOD \
        NUM_GPUS $NUM_GPUS \
        DATA_LOADER.NUM_WORKERS $NUM_WORKERS \
        DATA.USE_RAND_AUGMENT True \
        DATA.PATH_TO_DATA_DIR $DATA_DIR \
        DATA.PATH_TO_TROKEN_PT_DATA $TROKENS_PT_DATA \
        FEW_SHOT.K_SHOT $K_SHOT \
        FEW_SHOT.TRAIN_QUERY_PER_CLASS 6 \
        FEW_SHOT.TEST_QUERY_PER_CLASS 1 \
        FEW_SHOT.N_WAY $N_WAY \
        POINT_INFO.NAME $POINT_INFO_NAME \
        POINT_INFO.SAMPLING_TYPE cluster_sample \
        POINT_INFO.NUM_POINTS_TO_SAMPLE $NUM_POINTS_TO_SAMPLE \
        MODEL.FEAT_EXTRACTOR dino \
        MODEL.DINO_CONFIG dinov2_vitb14 \
        MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE True \
        MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE True
