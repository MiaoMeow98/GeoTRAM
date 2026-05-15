#!/bin/bash
#SBATCH --job-name=ssv2small_cross_attn_best_test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=4:00:00
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/ssv2small_cross_attn_best_test_%j.out
#SBATCH --partition=main,students

set -euo pipefail

source /home/s3758869/miniconda3/etc/profile.d/conda.sh
conda activate trokens

nvidia-smi

cd /home/s3758869/trokens-depth

export CONFIG_TO_USE=configs/trokens/ssv2_small/fusion_ablation/cross_attention.yaml
export EXP_NAME=ssv2small_cross_fusion_5way_1shot

export HTTP_PROXY=http://proxy.utwente.nl:3128
export HTTPS_PROXY=http://proxy.utwente.nl:3128
export http_proxy=http://proxy.utwente.nl:3128
export https_proxy=http://proxy.utwente.nl:3128

export WANDB_MODE=offline
export WANDB_SILENT=true
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TORCH_HOME=../models

export TROKENS_PT_DATA=/home/s3758869/trokens-depth/precompute_output/point_tracking
export DATA_DIR=/home/s3544648/mml/trokens-depth/precompute_output/ssv2_small

export TRAIN_OUTPUT_DIR=/home/s3758869/trokens-depth/results/$CONFIG_TO_USE/$EXP_NAME
export BEST_CHECKPOINT=$TRAIN_OUTPUT_DIR/checkpoints/checkpoint_best.pyth

if [[ ! -f $BEST_CHECKPOINT ]]; then
	echo "Best checkpoint not found: $BEST_CHECKPOINT" >&2
	exit 1
fi

export NUM_GPUS=1
export NUM_WORKERS=8
export N_WAY=5
export K_SHOT=1
export TRAIN_QUERY_PER_CLASS=6
export TEST_QUERY_PER_CLASS=1
export NUM_POINTS_TO_SAMPLE=256
export POINT_INFO_NAME=cotracker3_bip_fr_32_depthfast

export MASTER_PORT=$(shuf -i 10000-60000 -n 1)
export WANDB_ID=$(tr -dc 'a-zA-Z0-9' < /dev/urandom | fold -w 8 | head -n 1)
export TEST_EXP_NAME=${EXP_NAME}_best_test
export OUTPUT_DIR=$TRAIN_OUTPUT_DIR/test_best_1shot
mkdir -p "$OUTPUT_DIR"

echo "Testing cross-attention best checkpoint: $BEST_CHECKPOINT"

torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
	tools/run_net.py \
		--init_method env:// --new_dist_init \
		--cfg $CONFIG_TO_USE \
		TRAIN.ENABLE False \
		TEST.ENABLE True \
		TEST.CHECKPOINT_FILE_PATH $BEST_CHECKPOINT \
		WANDB.ID $WANDB_ID \
		WANDB.EXP_NAME $TEST_EXP_NAME \
		MASTER_PORT $MASTER_PORT \
		OUTPUT_DIR $OUTPUT_DIR \
		NUM_GPUS $NUM_GPUS \
		DATA_LOADER.NUM_WORKERS $NUM_WORKERS \
		DATA.USE_RAND_AUGMENT True \
		DATA.PATH_TO_DATA_DIR $DATA_DIR \
		DATA.PATH_TO_TROKEN_PT_DATA $TROKENS_PT_DATA \
		FEW_SHOT.K_SHOT $K_SHOT \
		FEW_SHOT.TRAIN_QUERY_PER_CLASS $TRAIN_QUERY_PER_CLASS \
		FEW_SHOT.TEST_QUERY_PER_CLASS $TEST_QUERY_PER_CLASS \
		FEW_SHOT.N_WAY $N_WAY \
		POINT_INFO.NAME $POINT_INFO_NAME \
		POINT_INFO.SAMPLING_TYPE cluster_sample \
		POINT_INFO.NUM_POINTS_TO_SAMPLE $NUM_POINTS_TO_SAMPLE \
		POINT_INFO.POINT_DIM 3 \
		POINT_INFO.HOD_ORIENTATION_HIST_TYPE 3d_interplane \
		MODEL.FEAT_EXTRACTOR dino \
		MODEL.DINO_CONFIG dinov2_vitb14 \
		MODEL.USE_DEPTH True \
		MODEL.USE_PRECOMPUTED_DEPTH False \
		MODEL.DEPTH.MODEL dpt \
		MODEL.DEPTH.ENCODER vitb \
		MODEL.DEPTH_EMBEDDER.OUTPUT_DEPTH_EMBED_DIM 768 \
		MODEL.FUSION.TYPE cross_attention \
		MODEL.FUSION.CROSS_ATTENTION_NUM_HEADS 4 \
		MODEL.FUSION.CROSS_ATTENTION_NUM_LAYERS 2 \
		MODEL.FUSION.CROSS_ATTENTION_USE_FFN True \
		MODEL.FUSION.CROSS_ATTENTION_ALONG_DIM spatial \
		MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE True \
		MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE True
