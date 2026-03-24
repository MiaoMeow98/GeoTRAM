#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=point_tracking
#SBATCH --output=logs/point_tracking_%j.log
#SBATCH --error=logs/point_tracking_%j.err

# Point Tracking Script with Depth Features
# Usage: bash scripts/start_point_tracking.sh

CSV_PATH="point_tracking/sample.csv"

BASE_FEAT_PATH="./dumps"

# Use depth features (true/false)
USE_DEPTH=true

# Save raw depth maps to pickle (uses more disk space)
SAVE_DEPTH_MAPS=false

# Depth model settings
DEPTH_ENCODER="vitl"          # Options: vits, vitb, vitl
DEPTH_INPUT_SIZE=518
DEPTH_MAX_RES=1280
USE_METRIC_DEPTH=false        # Use metric depth (false = relative)

# ============================================================================

echo "Running point tracking with depth parameters..."
echo "CSV: $CSV_PATH"
echo "Output: $BASE_FEAT_PATH"
echo "Depth: $USE_DEPTH"
echo ""

# Build command
CMD="python point_tracking/new_point_tracking.py --csv_path $CSV_PATH --base_feat_path $BASE_FEAT_PATH --make_vis --clustering_method bipartite"

# Add depth arguments if enabled
if [ "$USE_DEPTH" = true ]; then
    CMD="$CMD --use_depth --depth_encoder $DEPTH_ENCODER --depth_input_size $DEPTH_INPUT_SIZE --depth_max_res $DEPTH_MAX_RES"
    
    if [ "$USE_METRIC_DEPTH" = true ]; then
        CMD="$CMD --use_metric_depth"
    fi
    
    if [ "$SAVE_DEPTH_MAPS" = true ]; then
        CMD="$CMD --save_depth_maps"
    fi
fi

# Run
eval $CMD
