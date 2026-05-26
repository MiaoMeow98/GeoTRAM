#!/bin/bash
#SBATCH --job-name=hmdb_trokens_train_3d_interplane_1shot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=120:00:00
#SBATCH --constraint="a40|a100|l40|l40s|h200nvl|rtx6000pro"
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/hmdb_trokens_train_3d_interplane_1shot_%j.out
#SBATCH --partition=main,students

set -euo pipefail

source /home/s3758869/miniconda3/etc/profile.d/conda.sh
conda activate trokens

nvidia-smi

cd /home/s3758869/trokens-depth

# config, dataset, exp
export CONFIG_TO_USE=${CONFIG_TO_USE:-configs/trokens/hmdb51/3d_hod_only/hmdb_3d_interplane.yaml}
export DATASET=${DATASET:-HMDB51}
export EXP_NAME=${EXP_NAME:-1shot}

# Configure HTTP proxy necessary for HPC internet connection
export HTTP_PROXY=http://proxy.utwente.nl:3128
export HTTPS_PROXY=http://proxy.utwente.nl:3128
export http_proxy=http://proxy.utwente.nl:3128
export https_proxy=http://proxy.utwente.nl:3128

# Run W&B without requiring an API key on the compute node.
export WANDB_MODE=offline
export WANDB_SILENT=true
export WANDB_CONSOLE=off
export TQDM_DISABLE=${TQDM_DISABLE:-1}
export TROKENS_DISABLE_DEPTH_TQDM=${TROKENS_DISABLE_DEPTH_TQDM:-1}
export PYTORCH_ALLOC_CONF=expandable_segments:True


# Path to store PyTorch models and weights
export TORCH_HOME=../models

export TROKENS_PT_DATA=${TROKENS_PT_DATA:-/home/s3758869/trokens-depth/data_links/hmdb51}
export DATA_DIR=${DATA_DIR:-/home/s3644863/mml-data/HMDB51}

export OUTPUT_DIR=${OUTPUT_DIR:-./results/$CONFIG_TO_USE/$EXP_NAME}
mkdir -p $OUTPUT_DIR

export NUM_GPUS=1
export NUM_WORKERS=32
export MASTER_PORT=$(shuf -i 10000-60000 -n 1) 
export N_WAY=5
export K_SHOT=${K_SHOT:-1}
export TRAIN_QUERY_PER_CLASS=6
export TEST_QUERY_PER_CLASS=1
export NUM_POINTS_TO_SAMPLE=256
export POINT_INFO_NAME=${POINT_INFO_NAME:-"cotracker3_bip_fr_32_depthfast"}
export LOG_PERIOD=${LOG_PERIOD:-100}
export WANDB_ID=$(cat /dev/urandom | tr -dc 'a-zA-Z0-9' | fold -w 8 | head -n 1)

if [[ $NUM_GPUS -gt 0 ]]; then
	torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
		tools/run_net.py \
			--init_method env:// --new_dist_init \
			--cfg $CONFIG_TO_USE \
			WANDB.ID $WANDB_ID \
			WANDB.EXP_NAME $EXP_NAME \
			MASTER_PORT $MASTER_PORT \
			OUTPUT_DIR $OUTPUT_DIR \
			LOG_PERIOD $LOG_PERIOD \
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
			MODEL.FEAT_EXTRACTOR dino \
			MODEL.DINO_CONFIG dinov2_vitb14 \
			MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE True \
			MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE True
else
	python tools/run_net.py \
		--cfg $CONFIG_TO_USE \
		WANDB.ID $WANDB_ID \
		WANDB.EXP_NAME $EXP_NAME \
		MASTER_PORT $MASTER_PORT \
		OUTPUT_DIR $OUTPUT_DIR \
		LOG_PERIOD $LOG_PERIOD \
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
		MODEL.FEAT_EXTRACTOR dino \
		MODEL.DINO_CONFIG dinov2_vitb14 \
		MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE True \
		MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE True
fi
