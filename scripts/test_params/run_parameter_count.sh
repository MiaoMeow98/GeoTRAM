#!/bin/bash
set -euo pipefail

source /home/s3758869/miniconda3/etc/profile.d/conda.sh
conda activate trokens

cd /home/s3758869/GeoTRAM

export TORCH_HOME=${TORCH_HOME:-/home/s3758869/models}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}

python scripts/test_params/count_parameters.py "$@"
