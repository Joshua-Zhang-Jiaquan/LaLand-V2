#!/usr/bin/env bash
# CPU verification only. No private data, scheduler or GPU access required.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash -n experiments/icml2027/ops/worker.sh
bash -n experiments/icml2027/confirmation_ops/worker.sh
bash -n experiments/icml2027/context_ops/worker.sh
bash -n experiments/icml2027/transfer_ops/worker.sh
python scripts/icml2027-progress.py --check
python -m pytest --import-mode=importlib -q experiments/icml2027
