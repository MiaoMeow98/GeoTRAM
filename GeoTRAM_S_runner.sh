#!/bin/bash
set -euo pipefail

# Activate your environment first, e.g.:
#   conda activate geotram_env

# Repo root = directory containing this script
export REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# ---- User paths (edit these) ----
export DATA_DIR="/path/to/FSAR_datasets"
export GEOTRAM_PT_DATA="/path/to/GeoTRAM_PT_data"
export OUTPUT_DIR="${REPO_ROOT}/results"

# ---- Experiment ----
# How the dataset is chosen:
#   The code reads TRAIN.DATASET / TEST.DATASET from the YAML given by CONFIG_TO_USE.
#   Examples:
#     configs/ssv2_small/GeoTRAM_ssv2_small.yaml   -> Ssv2 (ssv2_small split)
#     configs/ssv2_full/GeoTRAM_ssv2_full.yaml     -> Ssv2 (ssv2_full split)
#     configs/ucf101/GeoTRAM_ucf101.yaml           -> UCF101
#     configs/hmdb51/GeoTRAM_hmdb51.yaml           -> HMDB51
#     configs/kinetics400/GeoTRAM_Kinetics.yaml    -> K400
export CONFIG_TO_USE="${REPO_ROOT}/configs/ssv2_small/GeoTRAM_ssv2_small.yaml"
export EXP_NAME=GeoTRAM_S_SSv2small_exp
export POINT_INFO_NAME="cotracker3_spectral_sampling"
export NUM_GPUS=1
export NUM_WORKERS=32
export N_WAY=5
export K_SHOT=1
export NUM_POINTS_TO_SAMPLE=256
export WANDB_MODE=offline
export MASTER_PORT
MASTER_PORT=$(shuf -i 10000-60000 -n 1)
export WANDB_ID
WANDB_ID=$(tr -dc 'a-zA-Z0-9' </dev/urandom | fold -w 8 | head -n 1)

mkdir -p "$OUTPUT_DIR"

# Bridge HF nested layout -> code-expected path (optional; skip if already laid out)
if [[ -n "${POINT_TRACKING_FEAT_SRC:-}" ]]; then
	mkdir -p "${GEOTRAM_PT_DATA}/${POINT_INFO_NAME}/ssv2"
	ln -sfn "$POINT_TRACKING_FEAT_SRC" \
		"${GEOTRAM_PT_DATA}/${POINT_INFO_NAME}/ssv2/feat_dump"
fi

run_args=(
	--cfg "$CONFIG_TO_USE"
	WANDB.ID "$WANDB_ID"
	WANDB.EXP_NAME "$EXP_NAME"
	MASTER_PORT "$MASTER_PORT"
	OUTPUT_DIR "$OUTPUT_DIR"
	NUM_GPUS "$NUM_GPUS"
	DATA_LOADER.NUM_WORKERS "$NUM_WORKERS"
	DATA.USE_RAND_AUGMENT True
	DATA.PATH_TO_DATA_DIR "$DATA_DIR"
	DATA.PATH_TO_GEOTRAM_PT_DATA "$GEOTRAM_PT_DATA"
	FEW_SHOT.K_SHOT "$K_SHOT"
	FEW_SHOT.TRAIN_QUERY_PER_CLASS 6
	FEW_SHOT.N_WAY "$N_WAY"
	POINT_INFO.NAME "$POINT_INFO_NAME"
	POINT_INFO.SAMPLING_TYPE cluster_sample
	POINT_INFO.NUM_POINTS_TO_SAMPLE "$NUM_POINTS_TO_SAMPLE"
	MODEL.FEAT_EXTRACTOR dino
	MODEL.DINO_CONFIG dinov2_vitb14
	MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE True
	MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE True
	MODEL.MOTION_MODULE.OUT_FEATURE_DIM 144
	MODEL.FUSION.TYPE self_attention
	MODEL.FUSION.SEMANTIC_FUSION_DIM 240
	FEW_SHOT.CLASSIFIER_MODE dual
	FEW_SHOT.TRAJ_SCORE_LAMBDA 0.3
	FEW_SHOT.TRAJ_REWEIGHT.SIM_CLS_SOURCE fusion
	FEW_SHOT.TRAJ_TOPK.ENABLE True
	FEW_SHOT.TRAJ_TOPK.RATIO 0.5
	FEW_SHOT.TRAJ_TOPK.APPLY_TO dual_only
)

if [[ "$NUM_GPUS" -gt 0 ]]; then
	torchrun --nproc_per_node="$NUM_GPUS" --master_port="$MASTER_PORT" \
		tools/run_net.py \
		--init_method env:// --new_dist_init \
		"${run_args[@]}"
else
	python tools/run_net.py "${run_args[@]}"
fi
