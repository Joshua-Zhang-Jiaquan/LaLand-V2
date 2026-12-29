# Opt-in continuation from 16K to 65,536

This worker starts from a frozen research or matched-control checkpoint at step **8,834**. It never launches a job, changes the historical run or advances beyond 65,536 positions. Preparing a plan requires a successful 16K development gate. A stopped or failed checkpoint stays held. The numerical and operator checks in [long_probe](../long_probe/README.md) cannot establish eligibility.

| Boundary | Global step | Total positions | Action |
|---|---:|---:|---|
| Last full 16K batch | 8,833 | 4,631,035,904 | Still missing the alignment batch |
| End of 16K | 8,834 | 4,631,290,880 | Verify a committed 16 × 15,936 batch, AdamW, ledger and gate |
| First 65K update | 8,835 | 4,632,339,456 | Save, hash and restore |
| First replay | 8,836 | 4,633,388,032 | Trace once, restore 8,835, compare the clean update and commit that update once |
| Profile review | 8,954 | 4,757,120,000 | Pin, restore and stop after 20 warmups and 100 measurements |
| End of 65K | 10,882 | 6,778,774,528 | Record the 65K development decision and stop |

The 65K stage consists of 16 training bundles, each covering 128 updates of 16 rows. Every update consumes 1,048,576 physical positions. Each of eight ranks processes two independent rows sequentially. The first backward stays inside DDP `no_sync`. The global denominators, original masks, row seeds, 10B learning-rate horizon, answer targets, absolute evidence labels and frozen teacher remain unchanged.

## What the continuation addresses

The default worker selects its packed path only for four rows per rank through 16K. The research model independently enforces that limit. Passing a larger packed shape would fail. This separate package reuses the original parameter names, embedding, archive, attention, routing and training objective. The optional research wrapper changes activation retention using the existing segment implementation. The 16K release, standalone evaluation API, inference paths and old sidecars remain as published.

* `{"mode":"stream"}` preserves the frozen recipe's original stream. The default segments have 4,096 positions with groups of 16. Existing streams with segments of 2,048 or 4,096 and group counts of 1 through 16 are supported. This is the only mode for dense, window, recurrent, sparse and hybrid controls.
* `{"mode":"segment","segment":4096,"chunk":512}` places one non-reentrant checkpoint around each segment and flattens tensor leaves in the prefix cache. Reconstruction uses fixed choices without inner CE or layer checkpoints. The same K/V history and differentiable recurrence bridge the cuts. All segment statistics accumulate before normalization. The complete segment's CE graph can become live during backward. Small projection chunks alone cannot remove that peak.
* `{"mode":"whole","keep":8,"chunk":1024,"limit_gib":60}` processes one complete 65,536-position research row. It retains the specified early encoder layers, or corresponding decoder layers for a flat model. Later layers use checkpoints. Each CE chunk decides once during the original forward whether to retain the graph. Set `limit_gib` to zero to checkpoint every chunk. A positive value permits retention below that local allocation threshold. Allocation-dependent choices are forbidden inside replayed segments.

The last two modes require a parent recipe with no explicit 65K stream entry. The following limits are initial testing bounds. Actual device measurements determine fitness.

| Model | Whole retained layers | Whole CE allocation threshold | Fixed segment maximum, masked / AR |
|---|---:|---:|---:|
| 200M | 0–12 | 0–64 GiB | 16,384 / 8,192 |
| 1B | 0–1 | 0–60 GiB | 4,096 / 2,048 |

Available CE chunks are 256, 512 and 1,024. Fixed segments are powers of two from 2,048 to the corresponding maximum. The original binary archive and its ordinary gradients remain in use. The sparse adjoint prototypes have no training switch. Longer rows can increase backward scatter traffic even with flat activation retention. The standalone 65K probe measures that operator cost separately.

Start comparison with the original stream and 4,096-position fixed replay at 200M. Qualify the whole row separately if the body and second accumulated row fit. At 1B, use the original stream as a reference and 2,048-position fixed replay first. Treat all throughput and memory gains as open questions. The existing [shape estimator](../costing/README.md) covers synthetic activations. It cannot guarantee an H100 fit.

## Reproducible import and launch

Use the reviewed release containing this package alongside the frozen base trainer, architecture, matched controls, evaluators and block model. A trusted outer launcher verifies the archive manifest and its files before execution. No historical recipe edit is required. Set `PARENT` to the frozen run directory, `CHECKPOINT_SHA` to its independently recorded step-8,834 weight-file digest, and `PLAN` to a new file outside that directory.

```bash
export PYTHONPATH="$RELEASE/experiments/icml2027:$RELEASE/experiments/hl-block200:$RELEASE"
python -m long_training prepare --parent "$PARENT" \
  --checkpoint-sha256 "$CHECKPOINT_SHA" \
  --policy '{"mode":"segment","segment":4096,"chunk":512}' --plan "$PLAN"
```

Preparation uses the original output metadata, a read-only CPU mapping of the pinned checkpoint and a shape-only model. It checks all parameter names, shapes and dtypes, both optimizer groups, learning rate, moments and every AdamW step counter. It reconstructs the prior 120-update profile, execution totals and 16K gate from development records. It requires the prior latest pointer at step 8,834, 16K history including its tail, cost ledger, replay, execution report, profile, cost rates, and development records at steps 128 and 8,834. Missing evidence or a failed gate closes admission. It does not open a corpus.

The canonical plan pins the extension, base source, parent release, checkpoint, sidecar, ledgers, profile, gate reports and execution policy. Record the printed `plan_sha256` as `PLAN_SHA` in the operator specification. A new policy uses a new output directory. The following invocation is for an already authorized single H100 node. Set `DATA` to the original verified bundle root. Add `--teacher "$TEACHER"` only when the inherited recipe pins a frozen latent teacher.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  --module long_training run --parent "$PARENT" --plan "$PLAN" \
  --plan-sha256 "$PLAN_SHA" --data "$DATA" --out "$OUT" --until 8954
```

The output directory must be dedicated to this plan, outside the parent and training data. The program verifies inventory manifests and the digests of each loaded bundle. Only 65K training bundles and matched development scoring are used. The original aggregate training timeline is copied once so that row numbers retain their global step. Charging begins at the parent's recorded cumulative hours. Retries keep their cost. The child's `source` field remains the frozen training dependency identity for the original checkpoint scorer. An additional mandatory `long_execution` records the complete plan. Child `release_sha256` identifies the actual execution archive. Recovery checks both identities and the exact data frontier.

Reuse the same command and output to resume. An earlier `--until` can end after the first or second update for inspection. A `pause` file or `STOP_EPOCH` requests a checkpointed stop. Output after the last committed cursor is separated on recovery. Before replacement, stale moments and gradients are released to reduce peak memory. First, replay, review and stage-end checkpoints are hash checked and reloaded. Recovery rejects a requested stop before the latest checkpoint.

## What qualifies

The discarded instrumented second update includes a scoped workaround for the lazy dense lower-right bias constructor. Only that constructor temporarily runs outside dispatch tracing. The clean replay uses the native implementation. Dense controls independently reconstruct visible triangular and full rectangular matrix work for all cuts, rows and layers. A missing or altered fused count closes the check.

The replay compares global losses, gradient norm, background, clipped gradient samples, model samples, AdamW moments and all step counters. Tensor comparisons use relative tolerance 0.002 and absolute tolerance 0.00001. The receipt records the maximum fraction of tolerance consumed. This samples gradients and parameters, so unobserved differences can remain. Corrected research memory must produce a sampled mass audit on every rank with zero nonfinite, nonpositive or near-cancellation coordinates. It does not establish numerical stability on every future input.

The allocator cap is 94.7% and the board estimate must stay below 96.8% during each update, replay and development check. Failure or OOM ends that attempt. Reduce whole-row retention before CE pressure, or lower the segment length for a large replay peak. Prepare and qualify any alternative independently from the same frozen parent. There is no in-place OOM retry, archive substitution or change of masks.

At step 8,954, review the printed `qualification_sha256` as `QUAL_SHA`. The verifier recomputes profiles, rates and replay totals, verifies hashes and inspects the committed optimizer. A receipt proves specific measurements and software identity. A separate operator decision is required to continue.

```bash
python -m long_training verify --parent "$PARENT" --plan "$PLAN" \
  --plan-sha256 "$PLAN_SHA" --out "$OUT" --qualification-sha256 "$QUAL_SHA"

python -m long_training compare --parent "$PARENT" \
  --candidate "$FIRST_OUT" "$FIRST_QUAL_SHA" \
  --candidate "$SECOND_OUT" "$SECOND_QUAL_SHA"
```

The comparison requires the same parent, source and release. It uses the original trainer's throughput and memory preference. A safely fitting candidate within 6% of peak measured throughput gets preference if mean board use and mean GPU-busy readings both exceed 90%. Otherwise the fastest qualified candidate wins. Busy percentage measures sampled activity. It cannot establish tensor-core efficiency. Check language and retrieval outcomes separately.

After external review, use the same run command with `--qualification-sha256 "$QUAL_SHA" --until 10882`. The worker cannot cross the 120-update stop without that reviewed digest. A successful 65K gate records `gate_65536=true`, `requires_131072=true` and `promotion=false`. The 131K probe requires its own approved operation. The full ordered confirmation packet remains pending until that check. No 524K standalone work is included.

## CPU verification

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -m pytest -q -p no:cacheprovider experiments/icml2027/long_training/tests
```

The tests use shape-only tensors for full widths, tiny FP32/BF16 models, two real CPU Gloo ranks, and a separate synthetic ledger with a miniature optimizer. The ledger binds the actual numerical step IDs while simulating telemetry and shortening the interval after qualification. These fixtures exercise the protocol. They provide no H100 speed, memory, quality or deployment result.

For latent denoising, construction explicitly moves the refiner's nonpersistent CPU projection to the student's device before optimizer creation and parent restoration. This matches the [16K adapter](../ops/LATENT.md). A state-dictionary load alone cannot place that buffer. The synthetic placement checks cover local and persistent state in streamed, fixed-segment and whole-row modes.
