#!/bin/bash
#SBATCH --job-name=fps_test
#SBATCH --gres=gpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=40GB
#SBATCH --time=2:00:00
#SBATCH --output=/home/s3758869/trokens-depth/scripts/slurm_outputs/fps_test_%j.out
#SBATCH --partition=main,students

set -euo pipefail

source /home/s3758869/miniconda3/etc/profile.d/conda.sh
conda activate trokens

# config, dataset, exp
export CONFIG_TO_USE=${CONFIG_TO_USE:-configs/trokens/ssv2_small/ssv2_small.yaml}
export DATASET=${DATASET:-Ssv2}
export EXP_NAME=${EXP_NAME:-ssv2small_baseline_5way_1shot}

# Configure HTTP proxy necessary for HPC internet connection
export HTTP_PROXY=http://proxy.utwente.nl:3128
export HTTPS_PROXY=http://proxy.utwente.nl:3128
export http_proxy=http://proxy.utwente.nl:3128
export https_proxy=http://proxy.utwente.nl:3128

# Run W&B without requiring an API key on the compute node.
export WANDB_MODE=offline
export WANDB_SILENT=true
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Path to store PyTorch models and weights
export TORCH_HOME=../models

nvidia-smi

cd /home/s3758869/trokens-depth

GPU_MEM_REQUIRED_MB=${GPU_MEM_REQUIRED_MB:-40000}
mapfile -t GPU_MEMS_MB < <(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
MAX_VISIBLE_GPU_MEM_MB=0
for GPU_MEM_MB in "${GPU_MEMS_MB[@]}"; do
  GPU_MEM_MB=${GPU_MEM_MB//[[:space:]]/}
  if (( GPU_MEM_MB > MAX_VISIBLE_GPU_MEM_MB )); then
    MAX_VISIBLE_GPU_MEM_MB=${GPU_MEM_MB}
  fi
done
if (( MAX_VISIBLE_GPU_MEM_MB < GPU_MEM_REQUIRED_MB )); then
  echo "No visible GPU has enough memory: max=${MAX_VISIBLE_GPU_MEM_MB} MiB, need at least ${GPU_MEM_REQUIRED_MB} MiB."
  exit 2
fi

BENCHMARK_BATCH_SIZE=${BENCHMARK_BATCH_SIZE:-5}
BENCHMARK_NUM_WARMUP=${BENCHMARK_NUM_WARMUP:-10}
BENCHMARK_NUM_ITERS=${BENCHMARK_NUM_ITERS:-50}
RESULTS_DIR=${RESULTS_DIR:-/home/s3758869/trokens-depth/scripts/fps_results}
RESULTS_FILE="${RESULTS_DIR}/fps_${SLURM_JOB_ID:-manual}_bs${BENCHMARK_BATCH_SIZE}.json"
mkdir -p "${RESULTS_DIR}"

if (( "$#" > 0 )); then
  CONFIGS=("$@")
else
  CONFIGS=(
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/additive/additive_fusion.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/concat/concat_fusion.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/self_attention/self_attention_w_lpe.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/self_attention/self_attention_w_fpe.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/self_attention/self_attention_w_pe_w_ffn.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/self_attention/self_attention_w_ffn.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/gated_fusion/gated_fusion.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/cross_attention/temporal/cross_attention.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/cross_attention/temporal/cross_attention_w_ffn.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/cross_attention/temporal/cross_attention_w_gated_fusion.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/cross_attention/temporal/cross_attention_w_ffn_w_gated_fusion.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/cross_attention/spatial/cross_attention_w_ffn.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/cross_attention/spatial/cross_attention_w_gated_fusion.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/cross_attention/spatial/cross_attention_w_ffn_w_gated_fusion.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/cross_attention/both/cross_attention.yaml"
    "/home/s3758869/trokens-depth/configs/trokens/ssv2_small/fusion_ablation/self_cross_attention/self_cross_attention_temporal.yaml"
  )
fi

CONFIG_LIST="${TMPDIR:-/tmp}/trokens_fps_configs_${SLURM_JOB_ID:-$$}.txt"
trap 'rm -f "${CONFIG_LIST}"' EXIT
printf "%s\n" "${CONFIGS[@]}" > "${CONFIG_LIST}"

echo "============================================================"
echo "Running FPS benchmark for ${#CONFIGS[@]} config(s)"
echo "Batch size: ${BENCHMARK_BATCH_SIZE}"
echo "Results: ${RESULTS_FILE}"
echo "Started at: $(date)"
echo "============================================================"

python tools/benchmark_fps.py \
  --batch_configs "${CONFIG_LIST}" \
  --batch_size "${BENCHMARK_BATCH_SIZE}" \
  --num_warmup "${BENCHMARK_NUM_WARMUP}" \
  --num_iters "${BENCHMARK_NUM_ITERS}" \
  --output "${RESULTS_FILE}"

echo "Finished at: $(date)"
