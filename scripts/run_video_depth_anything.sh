#!/bin/bash
# parameters for slurm
#SBATCH -c 2                          # number of cores, 1
#SBATCH --gres=gpu:1                  # number of gpus 1, remove if you don't use gpu's
#SBATCH --mem=1gb                     # Job memory request
#SBATCH --mail-type=FAIL          # email status changes (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --time=1:00:00                # time limit 1h
#SBATCH --partition=main,students
cd ../vda_repo
hostname
module load nvidia/cuda-10.1 
# Load your environment (adjust based on how you set up your model)
# source activate your_env_name 

python run.py \
    --input_video ./assets/example_videos/davis_rollercoaster.mp4 \
    --output_dir ./outputs \
    --encoder vits \
    # --metric
