#!/usr/bin/env bash
#SBATCH --job-name=mahjong-csil
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
course=/cs/class/cs291i/env1
env_root="${MAHJONG_ENV_ROOT:-$HOME/.venvs}"
prefix="$env_root/mahjong-csil-cu12"
mode="${1:-smoke}"
export PYTHONNOUSERSITE=1
export JAX_PLATFORMS=cuda
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$PWD/results/jax-cache}"

if [[ ! -r models/ukeire-teacher-bc.npz && ( "$mode" == smoke || "$mode" == setup-smoke ) ]]; then
    echo "Submit from the unpacked project containing models/ukeire-teacher-bc.npz." >&2
    exit 2
fi
echo "Host $(hostname), Slurm job ${SLURM_JOB_ID:-interactive}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

compatible() {
    [[ -x "$1" ]] || return 1
    "$1" - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

if sys.version_info < (3, 12):
    sys.exit("The trainer uses Python 3.12 or later.")
for line in Path("requirements.txt").read_text().splitlines():
    line = line.split("#", 1)[0].strip()
    if line:
        name, expected = line.split("==")
        try:
            actual = version(name)
        except PackageNotFoundError:
            sys.exit(f"{name} is missing from {sys.executable}")
        if actual != expected:
            sys.exit(f"{name} {actual} in {sys.executable}; project needs {expected}")
PY
}

if [[ -z "${MAHJONG_PYTHON:-}" ]]; then
    if compatible "$prefix/bin/python" && { [[ "$mode" != setup-smoke ]] || "$prefix/bin/python" -m scripts.check_gpu; }; then
        MAHJONG_PYTHON="$prefix/bin/python"
    elif compatible "$course/bin/python" && "$course/bin/python" -m scripts.check_gpu; then
        MAHJONG_PYTHON="$course/bin/python"
    elif [[ "$mode" == setup-smoke ]]; then
        mkdir -p "$env_root"
        # Serialize package installation if two setup jobs are submitted together.
        (
            flock -x 9
            if [[ ! -x "$prefix/bin/python" ]]; then
                if command -v python3.12 >/dev/null && python3.12 -c 'import venv, ensurepip'; then
                    python3.12 -m venv "$prefix"
                elif [[ -x "$course/bin/python" ]] && "$course/bin/python" -c 'import sys, venv, ensurepip; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 14))'; then
                    "$course/bin/python" -m venv "$prefix"
                else
                    conda_bin="${CONDA_EXE:-conda}"
                    "$conda_bin" create -y --prefix "$prefix" python=3.12 pip
                fi
            fi
            echo "Installing the project dependencies in $prefix"
            "$prefix/bin/python" -m pip install --no-cache-dir -r requirements-gpu.txt
            "$prefix/bin/python" -m pip check
        ) 9>"$env_root/.mahjong-csil-setup.lock"
        MAHJONG_PYTHON="$prefix/bin/python"
    else
        echo "Submit 'sbatch cluster/csil.sbatch setup-smoke' first, or export MAHJONG_PYTHON." >&2
        exit 2
    fi
fi
export MAHJONG_PYTHON
echo "Training interpreter: $MAHJONG_PYTHON"
case "$mode" in
    setup-smoke|smoke)
        exec bash cluster/gpu.sbatch scripts.cluster_smoke --run "models/csil-smoke-${SLURM_JOB_ID:-$$}" ;;
    *)
        exec bash cluster/gpu.sbatch "$@" ;;
esac
