# Read-only 131,072-position development review

The [65,536-position worker](../long_training/README.md) ends at step **10,882** after **6,778,774,528** positions. Its terminal checkpoint must still be pending a separate 131K review. This package runs the original trainer's development call at exactly 131,072 with retrieval enabled. It has no width switch, scheduler, optimizer step, fallback, continuation command or permission to promote a model. The standalone 524K test stays disabled.

Use an observer checkout containing this package and the frozen dependencies from `a6a18054ff597267c6733697a288ba8bbdee336cf71218d066809ad12dcbc501`. The observer checks a digest of 57 source files, including the original trainer, model, control families, evaluation, 65K worker, schedule and confirmation gate logic. Its own Python sources are pinned by the measurement plan. Keep the original receipts, model files and source trees immutable.

## Custody and commands

Prepare and verify on CPU. The worker command is for one separately authorized node with eight H100s. Use fresh paths outside both training directories and the development data root. The four input hashes must come from previously authenticated records.

- `TRAIN_PLAN_SHA` commits to the canonical 65K continuation plan. It equals the digest printed by `long_training prepare`. The archived `continuation.json` can differ in whitespace.
- `QUAL_SHA` authenticates the externally reviewed `qualification-65536.json` from step 8,954.
- `CHECKPOINT_SHA` and `DEV_SHA` are byte digests of `step-010882.pt` and `dev-10882.json` respectively.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"

python -m long_dev131 prepare --parent "$PARENT16" --child "$OUT65" \
  --continuation-sha256 "$TRAIN_PLAN_SHA" --qualification-sha256 "$QUAL_SHA" \
  --checkpoint-sha256 "$CHECKPOINT_SHA" --dev-sha256 "$DEV_SHA" --plan "$PLAN131"

torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  --module long_dev131 run --parent "$PARENT16" --child "$OUT65" \
  --plan "$PLAN131" --plan-sha256 "$PLAN131_SHA" --data "$DATA" --out "$OUT131"

python -m long_dev131 verify --parent "$PARENT16" --child "$OUT65" \
  --out "$OUT131" --complete-sha256 "$COMPLETE_SHA" --checkpoint-sha256 "$CHECKPOINT_SHA"
```

Retain the `plan_sha256` independently as `PLAN131_SHA` before authorizing the measurement. Retain the worker's `complete_sha256` separately as `COMPLETE_SHA`. A digest establishes integrity relative to an independent commitment. It cannot establish approval, timestamp, data provenance or hardware identity.

## Evidence and limits

1. Admission reuses the historical worker's parent, profile, qualification and AdamW verifiers. It checks the imported timeline, short alignment batch, output status, terminal restore, checkpoint bytes, billed hours, source and training frontier, and reconstructs the development evidence. It requires `gate_65536=true`, `requires_131072=true` and `promotion=false`. Passing flags alone are insufficient. The check authenticates training release identifiers from the approved checkpoints without opening training shards.
2. Only the step-10,882 student is measured. It is created using the original execution policy with gradients disabled. No teacher or optimizer is loaded on a GPU. The native panel evaluates 256 natural 16K documents over English, Chinese, mathematics and QA, 40 constructed bilingual 131K streams, 40 single-key probes and the separate fixed 32-document linked development panel. The 65K and 131K constructed scores must refer to the same suffixes. A memory estimate at or above 96.8% invalidates the result. The allocator fraction remains 94.7%.
3. Replay checks the native reductions, linked coverage, query identities, probe gaps and ordered profiles. The registered 131K gate uses the same references as the 65K transition, step 128 and step 8,834. At least two net recoveries per language are required. Routed models also need 14 of 20 region hits per language. Unrouted controls report unavailable routing. Short causal loss and, for diffusion, masked loss may increase by at most 2% in each domain against each reference. The constructed scores and linked answers remain separate diagnostics.
4. A failed development threshold produces a verified negative result. Missing evidence, a changed source or an incomplete run cannot yield a valid completion receipt. Evaluation GPU-hours equal eight times the maximum synchronized worker interval divided by 3,600. The interval covers initialization, worker-side verification, model loading, scoring, memory sampling and final input validation. It excludes output publication, scheduler provisioning and CPU preparation or readback. Keep the previous cumulative trainer hours and the new evaluation cost separate. The scheduler ledger remains authoritative.

Only `aggregate.json` is eligible for publication review. Keep the native report `gate-131072-10882.json`, `plan.json`, `measurement.json` and `complete.json` private. Replaying the receipt reconstructs metrics from the private rows and original evidence. It cannot independently regenerate predictions without the authorized measurement.

## Training and confirmation handoff

```python
from long_dev131.verify import replay
result = replay(parent16, out65, out131,
                expected_sha256=complete_sha, checkpoint_sha256=checkpoint_sha)
```

The caller checks `result["passed"]` and its independent authorization before any further work. Other fields include the native `report`, public-review `summary`, `previous_hours`, `evaluation_gpu_hours`, `qualification_sha256`, `continuation_sha256` and `plan_sha256`. The private `stage_prefix` contains the reconstructed step-128 baseline and first two rows for `confirmation.stages.review`. In that derived view alone the joint boundary result is represented by the historical review schema's Boolean promotion field and `check_131072` holds the separate report. The original 65K record stays pending and the public summary always retains `promotion=false`. The confirmation custodian must supply the authentic registered run, variant and order identities. No sealed or independent confirmation panel is opened.

## Synthetic checks

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  python -m pytest -q --import-mode=importlib -p no:cacheprovider \
  experiments/icml2027/long_dev131/tests \
  experiments/icml2027/long_training/tests/test_resume.py \
  experiments/icml2027/confirmation/tests/test_stages.py \
  experiments/icml2027/evaluation/tests/test_development.py \
  experiments/icml2027/evaluation/tests/test_controls.py
```

The tests exercise the actual 2,048-step continuation loop on a miniature CPU model with generated numerical updates. They use fabricated panel rows and mock the accelerator boundary. They measure no production quality, capacity or speed.
