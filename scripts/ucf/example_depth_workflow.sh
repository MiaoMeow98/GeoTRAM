#!/bin/bash
#SBATCH --partition=main,students
#SBATCH --job-name=example_depth_workflow
#SBATCH --gres=gpu:1
#SBATCH --time=60:00:00
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/example_depth_workflow_%j.out

set -e

echo "Job ID: $SLURM_JOB_ID"
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

REPO_ROOT="/home/s3758869/trokens-depth"
CONDA_ROOT="/home/s3758869/miniconda3"
CONDA_ENV_NAME="trokens"
CONDA_ENV_PREFIX="${CONDA_ROOT}/envs/${CONDA_ENV_NAME}"
CONDA_SH="${CONDA_ROOT}/etc/profile.d/conda.sh"
VIDEO_READER_LIBS="${CONDA_ENV_PREFIX}/lib/python3.10/site-packages/video_reader.libs"
POINT_TRACKING_SCRIPT="${REPO_ROOT}/point_tracking/new_point_tracking_fast_latseven.py"
MANIFEST_SCRIPT="${REPO_ROOT}/point_tracking/generate_video_manifest_csv.py"

source "${CONDA_SH}"
conda activate "${CONDA_ENV_NAME}"

cd "${REPO_ROOT}"

export VIDEOS_ROOT="/home/s2913879/mml-project/video-fsar-data/ucf"
export DATASET_NAME="ucf"
export OUTPUT_BASE="/home/s3758869/trokens-depth/precompute_output"
export PT_OUTPUT="${OUTPUT_BASE}/point_tracking"
export DEPTH_OUTPUT="${OUTPUT_BASE}/depth_precompute"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/vda_repo:${PYTHONPATH:-}"
export PATH="${CONDA_ENV_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${VIDEO_READER_LIBS}:${CONDA_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MANIFEST_CSV="${OUTPUT_BASE}/video_manifest.csv"
export CUDA_LAUNCH_BLOCKING=1 
mkdir -p "${OUTPUT_BASE}" "${PT_OUTPUT}" "${DEPTH_OUTPUT}"

CUDA_LAUNCH_BLOCKING=1 python "${POINT_TRACKING_SCRIPT}" \
    --csv_path "$MANIFEST_CSV" \
    --base_feat_path "$PT_OUTPUT" \
    --use_depth \
    --disparity_to_depth true \
    --save_depth_maps \
    --depth_batch_size 1 \
    --depth_encoder vits \
    --device cuda
