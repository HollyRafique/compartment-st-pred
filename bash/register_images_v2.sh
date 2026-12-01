#!/bin/bash
#$ -cwd
#$ -l tmem=70G
#$ -l gpu=true
#$ -pe gpu 1
#$ -R y
#$ -l h_rt=96:00:00
#$ -j y
#$ -N register_images_v2

# Submit from the repo root. REG_REPO_DIR can point to an alternate checkout.
# Python environment: numpy, opencv-python-headless, openslide-python,
# tifffile, imagecodecs, zarr, scikit-image, PyYAML and CUDA-enabled torch.
set -eo pipefail

repo_dir="${REG_REPO_DIR:-${SGE_O_WORKDIR:-$PWD}}"
cd "$repo_dir"

export LD_LIBRARY_PATH="/share/apps/openslide-3.4.1/lib:/usr/lib64:${LD_LIBRARY_PATH:-}"
export PATH="$HOME/.local/bin:$PATH"
source /share/apps/source_files/python/python-3.11.9.source

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${NSLOTS:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "Host: $(hostname)"
date
if command -v nvidia-smi >/dev/null; then nvidia-smi -L; fi

command=(python3 src/register_images_v2.py --config "${REG_CONFIG:-config/register_images_v2.yaml}")
if [[ -n "${REG_DATA_ROOT:-}" ]]; then command+=(--data-root "$REG_DATA_ROOT"); fi
if [[ -n "${REG_OUTPUT_ROOT:-}" ]]; then command+=(--output "$REG_OUTPUT_ROOT"); fi
if [[ -n "${REG_MANIFEST:-}" ]]; then command+=(--manifest "$REG_MANIFEST"); fi

/usr/bin/time -v "${command[@]}" "$@"
date
