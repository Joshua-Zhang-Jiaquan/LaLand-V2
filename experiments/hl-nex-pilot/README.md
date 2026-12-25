# Exact trainer for the Nex-N3 H/L pilot

[**Latest pilot checkpoints and FP8 training trial**](../../results/hl-nex-progress/README.md)

[Recovery and H-path audit](../../results/hl-nex-pilot/REVIEW.md) · [Run fingerprints](../../results/hl-nex-pilot/runs.csv) · [H contribution controls](controls/README.md)

Attempts a05 and a06 ran the same trainer. Its `hl_config.identity()` is `477faa9f3af5e1aae411ec361816391988675d10e7b2f305be01946329958a7b`. This covers the package's Python sources, JSON recipes and launcher. The [seven training-side files](overlay/laland) preserve the original bytes, including formatting. The remaining files come from the repository at this revision. The regular package and its release policy remain unchanged.

## Reconstruct and verify

Use the checkout that introduced this directory with the project's H/L and test dependencies installed. From its repository root, run the following in Bash. The destination must be new. No GPU, cluster, training examples or checkpoints are needed for these checks.

```bash
set -euo pipefail
pilot="$PWD/experiments/hl-nex-pilot"
work=$(mktemp -d)
python "$pilot/materialize.py" "$work/source"
(
  cd "$work/source"
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
  export PYTHONPATH="$PWD:$pilot${PYTHONPATH:+:$PYTHONPATH}"
  python -c 'from laland.hl_config import identity; print(identity())'
  bash -n laland/hl.sh
  python -m pytest -q tests
  for check in "$pilot"/checks/*.py; do python "$check"; done
)
```

Both printed fingerprints should match the value above. [materialize.py](materialize.py) refuses a mismatched source tree. The repository suite passed all 181 tests on the reconstructed trainer. The [six CPU checks](checks) exercise the memory boundary, CE loss and gradients, partial activation retention, two-process distributed equivalence for both optimizations, and simulated candidate selection. The selection check uses synthetic counters so it can run without the original logs.

## What ran on eight H100s

| Setting | K before OOM | I after restore | H fallback |
|---|---:|---:|---:|
| Activation budget (GiB) | 46 | 40 | 38 |
| Minimum bucket width | 256 | 128 | 256 |
| Live memory limit for CE caching (GiB) | 59 | 54 | Disabled |

All three use microbatch 16 per worker, one accumulation step, 4,096 positions per window, CE chunks of 4,096 rows, deferred synchronization, scan group 16 and tile 32. Training uses seed 42, two rounds with history and stride 8. The 3,815-step schedule starts with 954 L-only updates. The resumed job keeps the original horizon and saves every 250 steps. The launcher used expandable allocator segments. Memory limits and their interpretation are covered in the [audit](../../results/hl-nex-pilot/REVIEW.md).

- [hl_train.py](overlay/laland/hl_train.py), [hl_model.py](overlay/laland/hl_model.py), [muir.py](overlay/laland/muir.py) and [hl_objective.py](overlay/laland/hl_objective.py) implement the training loop, grouped scans, selective activation retention and cached CE.
- [hl.sh](overlay/laland/hl.sh), [hl_screen.py](overlay/laland/hl_screen.py) and [hl_release.py](overlay/laland/hl_release.py) separate disposable timing trials from qualification and training.
- [parallel_ingest.py](parallel_ingest.py) and [tune.py](tune.py) record the packing and selection logic. [import1250.py](import1250.py) and [resume1250.sh](resume1250.sh) preserve the pinned checkpoint checks, permitted configuration differences, hardware requalification and fallback sequence.

The last four files are the run-specific helpers. The shell fragment expects an enclosing allocation script, prepared storage and private run artifacts. It cannot resume training from this public checkout alone. Dataset files, checkpoint weights, optimizer shards, job credentials and machine-specific launch settings remain on the training infrastructure.
