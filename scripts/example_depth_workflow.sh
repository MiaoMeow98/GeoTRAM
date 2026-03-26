#!/bin/bash
#SBATCH --job-name=example_depth_workflow
#SBATCH --partition=students
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=128:00:00
#SBATCH --mem=20GB
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/example_depth_workflow_%j.out
set -e 

# Configuration
export VIDEOS_ROOT="/home/s2913879/mml-project/video-fsar-data/ucf"  
export DATASET_NAME="ucf" 
export OUTPUT_BASE="./precompute_output"
export PT_OUTPUT="${OUTPUT_BASE}/point_tracking"
export DEPTH_OUTPUT="${OUTPUT_BASE}/depth_precompute"
export PYTHONPATH=/home/s3758869/trokens-depth:$PYTHONPATH # set this to your root project path
export LD_LIBRARY_PATH=/home/s3758869/miniconda3/envs/trokens/lib/python3.10/site-packages/video_reader.libs:$LD_LIBRARY_PATH

echo "=========================================="
echo "Depth Precomputation Workflow"
echo "=========================================="
echo ""

echo "Step 0: Generating video manifest CSV..."
python point_tracking/generate_video_manifest_csv.py \
    --root-dir "$VIDEOS_ROOT" \
    --dataset-name "$DATASET_NAME" \
    --output-csv "${OUTPUT_BASE}/videos_manifest.csv"

export MANIFEST_CSV="${OUTPUT_BASE}/videos_manifest.csv"

echo ""
echo "Step 1: Running point tracking..."

python point_tracking/new_point_tracking.py \
  --csv_path "$MANIFEST_CSV" \
  --base_feat_path "$PT_OUTPUT" \
  --num_frames_clustering 32 \
  --debug_mode \
  --device cpu

echo "Step 2: Precomputing depth maps..."

python point_tracking/precompute_depth_maps.py \
    --input-csv "$MANIFEST_CSV" \
    --feat-dir "$PT_OUTPUT" \
    --output-dir "$DEPTH_OUTPUT" \
    --encoder vitl \
    --debug \
    --device cuda
