#!/bin/bash
#SBATCH --job-name=rrl_rs
#SBATCH --account=co_rail
#SBATCH --partition=savio4_gpu
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --output=/global/home/users/r112358/logs/%x_%A_%a.out
#SBATCH --error=/global/home/users/r112358/logs/%x_%A_%a.err
#SBATCH --exclude=n0139.savio4,n0141.savio4,n0142.savio4
# Usage: sbatch --qos=rail_gpu4_high --array=0-22:2 scripts/sweep.sbatch   (and 1-23:2 on normal)
# Env: CONFIG (yaml, default configs/sweep.yaml), DOMAIN (domain key), CONDA_ENV (default dsrl_pi0).
set -eo pipefail
ENV=/global/scratch/users/r112358/miniconda3/envs/${CONDA_ENV:-dsrl_pi0}
export PATH="${ENV}/bin:${PATH}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/global/home/users/r112358/.mujoco/mujoco210/bin:/usr/lib/nvidia"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES:-0}"
export OPENPI_DATA_HOME=/global/scratch/users/r112358/pi0_checkpoint
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45
export PYTHONUNBUFFERED=1
if [[ "${CONDA_ENV:-dsrl_pi0}" == dsrl_pi0 ]]; then
  PI0=/global/home/users/r112358/dsrl_pi0
  export PYTHONPATH="${PI0}:${PI0}/LIBERO:${PI0}/openpi/src:${PYTHONPATH:-}"
fi
cd /global/home/users/r112358/residual_rl
python sweep.py ${CONFIG:+--config "${CONFIG}"} ${DOMAIN:+--domain "${DOMAIN}"} --run "${SLURM_ARRAY_TASK_ID}"
