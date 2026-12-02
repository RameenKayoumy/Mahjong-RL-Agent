#!/usr/bin/env bash
#SBATCH --job-name=mahjong-rl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
python_bin="${MAHJONG_PYTHON:-$HOME/.venvs/mahjong-cu12/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Set MAHJONG_PYTHON to the Linux environment's Python executable. See docs/CLUSTER.md." >&2
    exit 2
fi

# Respect the scheduler's CUDA_VISIBLE_DEVICES. Fail early if CUDA cannot initialize.
export JAX_PLATFORMS=cuda
export PYTHONUNBUFFERED=1
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/mahjong-rl/jax}"
echo "Host $(hostname), job ${SLURM_JOB_ID:-interactive}, directory $PWD"
"$python_bin" -m scripts.check_gpu
if (( $# )); then
    exec "$python_bin" -m "$@"
fi
