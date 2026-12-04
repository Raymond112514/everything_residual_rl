#!/bin/bash
#SBATCH --job-name=rr_fake_wandb
#SBATCH --account=co_rail
#SBATCH --partition=savio4_gpu
#SBATCH --qos=rail_gpu4_high
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --exclude=n0139.savio4,n0141.savio4,n0142.savio4
#SBATCH --output=/global/home/users/r112358/logs/%x_%j.out
#SBATCH --error=/global/home/users/r112358/logs/%x_%j.out
# Fake-domain run with wandb logging on, to inspect the logged format.
set -eo pipefail
ENV=/global/scratch/users/r112358/miniconda3/envs/dsrl_libero
export PATH="${ENV}/bin:${PATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd /global/home/users/r112358/residual_rl
for m in pca identity; do
  python train.py --config configs/fake.yaml --domain fake --map $m --residual_scale 0.1 --utd 2 --seed 0
done
