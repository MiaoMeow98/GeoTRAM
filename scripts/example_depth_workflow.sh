#!/bin/bash
#SBATCH --job-name=example_depth_workflow
#SBATCH --partition=students
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=144:00:00
#SBATCH --mem=20GB
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/example_depth_workflow_%j.out
set -e

echo "Job ID: $SLURM_JOB_ID"
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ENV_PREFIX="/home/s3758869/miniconda3/envs/trokens"
PYTHON_BIN="${CONDA_ENV_PREFIX}/bin/python"
VIDEO_READER_LIBS="${CONDA_ENV_PREFIX}/lib/python3.10/site-packages/video_reader.libs"

cd "${REPO_ROOT}"

export VIDEOS_ROOT="/home/s2913879/mml-project/video-fsar-data/ucf"
export DATASET_NAME="ucf"
export OUTPUT_BASE="${REPO_ROOT}/precompute_output"
export PT_OUTPUT="${OUTPUT_BASE}/point_tracking"
export DEPTH_OUTPUT="${OUTPUT_BASE}/depth_precompute"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/vda_repo:${PYTHONPATH:-}"
export PATH="${CONDA_ENV_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${VIDEO_READER_LIBS}:${CONDA_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MANIFEST_CSV="${OUTPUT_BASE}/videos_manifest.csv"

"${PYTHON_BIN}" point_tracking/new_point_tracking_fast.py \
    --csv_path "$MANIFEST_CSV" \
    --base_feat_path "$PT_OUTPUT" \
    --use_depth \
    --save_depth_maps \
    --depth_batch_size 8 \
    --depth_model_batch_size 4 \
    --depth_encoder vitb \
    --device cuda
