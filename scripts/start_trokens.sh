#!/bin/sh
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G

export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi

# Set Config name (e.g., ssv2_small,ssv2_full, hmdb, k400, finegym)
export CONFIG_TO_USE=ucf
export DATASET=UCF-101
export EXP_NAME=trokens_release
export SECONDAY_EXP_NAME=sample_exp

# Configure HTTP proxy necessary for HPC internet connection
export HTTP_PROXY=http://proxy.utwente.nl:3128
export HTTPS_PROXY=http://proxy.utwente.nl:3128
export http_proxy=http://proxy.utwente.nl:3128
export https_proxy=http://proxy.utwente.nl:3128

# Path to store PyTorch models and weights
export TORCH_HOME=../models

# Path to pre-computed Trokens point tracking data and few shot info from huggingface.
export TROKENS_PT_DATA=/home/s2913879/mml-project/point-tracking-data
# Base output directory for experiments
export BASE_OUTPUT_DIR=../results

bash scripts/trokens.sh $CONFIG_TO_USE
