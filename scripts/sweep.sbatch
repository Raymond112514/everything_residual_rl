#!/bin/bash
#SBATCH --job-name=rrl_rs
#SBATCH --account=co_rail
#SBATCH --partition=savio4_gpu
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --exclude=n0139.savio4,n0141.savio4,n0142.savio4
# Usage: sbatch --qos=rail_gpu4_high --array=0-22:2 scripts/sweep.sbatch   (and 1-23:2 on normal)
# Env: CONFIG (yaml, default configs/sweep.yaml), DOMAIN (domain key), CONDA_ENV (default dsrl_pi0).
# Machine paths come from configs/paths.env (see paths.env.example).
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs
set -a
# shellcheck disable=SC1091
source "${ROOT}/configs/paths.env"
set +a
ENV="${CONDA_ROOT}/envs/${CONDA_ENV:-dsrl_pi0}"
export PATH="${ENV}/bin:${PATH}"
if [[ -n "${MUJOCO_BIN:-}" ]]; then
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${MUJOCO_BIN}:/usr/lib/nvidia"
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES:-0}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45
export PYTHONUNBUFFERED=1
if [[ "${CONDA_ENV:-dsrl_pi0}" == dsrl_pi0 && -n "${DSRL_PI0:-}" ]]; then
  export PYTHONPATH="${DSRL_PI0}:${DSRL_PI0}/LIBERO:${DSRL_PI0}/openpi/src:${PYTHONPATH:-}"
fi
python sweep.py ${CONFIG:+--config "${CONFIG}"} ${DOMAIN:+--domain "${DOMAIN}"} --run "${SLURM_ARRAY_TASK_ID}"
