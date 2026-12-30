# Finalist development worker

This worker supports only the fixed development panel. Validation to date used CPU simulations. A production run requires a separately approved eight-H100 allocation. The package has no scheduler, restart, checkpoint search, test-panel option or promotion logic.

## Inputs and custody

Use the [finalist clock rule](../finalist_dev/README.md) to choose the exact checkpoint identities before preparing a plan. The operations owner independently verifies the first eligible published step and the 2,048 endpoint, then supplies the ordered payload SHA-256 list. The worker verifies identities and measurements. The independent clock review still decides whether those checkpoints qualify.

List one to four arms contiguously with a maximum of eight checkpoint arguments. For each arm give the earlier matched-cost checkpoint first and the terminal checkpoint second. If the cost and terminal identities coincide, give that terminal checkpoint once or repeat the identical endpoint. The worker measures an identical pair once. It rejects missing terminals, repeated earlier entries, different releases within an arm, mismatched metadata, changed input order, unregistered source code and duplicate identities across arms.

Use one frozen reader release for all stages of an invocation. It must contain the exact trainer and model implementations accepted by `evaluation.score_checkpoint.load` plus the additive development observer and worker packages. Use separate invocations for incompatible source versions. Keep the workload and scoring implementations identical when comparing them. Preserve the approved release snapshot and independently recorded plan and completion digests.

The original development reader resolves the only panel. Its fixed SHA-256 is `214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2`. The worker pins the tokenizer and checks the complete CPU panel's shape, bytes and five timing inputs. Obtain `WORKLOAD_SHA` from the reviewed finalist shortlist's `serving_workload` field. This commitment equals `evaluation.long_context.digest(finalist_dev.profiler.workload(evaluate.panel(root)))`. It differs from the public policy digest.

## Prepare on CPU

Use fresh private output directories. The following two-arm example assumes four distinct checkpoints. Supply each arm's own approved cost and terminal receipts in the same order.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m finalist_worker prepare \
  --data "$ROOT" \
  --checkpoint "$A_COST" "$A_END" "$B_COST" "$B_END" \
  --sha256 "$A_COST_SHA" "$A_END_SHA" "$B_COST_SHA" "$B_END_SHA" \
  --workload "$WORKLOAD_SHA" --out "$PLAN_DIR"
```

Review `plan.json` and record its file SHA-256 independently as `PLAN_SHA`. The plan contains identities, commitments and role assignments. It holds no filesystem paths, input tokens or expected answers.

## Execute on the approved node

```sh
torchrun --standalone --nproc_per_node=8 --module finalist_worker run \
  --data "$ROOT" \
  --checkpoint "$A_COST" "$A_END" "$B_COST" "$B_END" \
  --plan "$PLAN_DIR/plan.json" --expected "$PLAN_SHA" --out "$RESULT_DIR"
```

Each checkpoint loads with the original strict loader on all eight ranks. Each rank runs its 16K shard, covering a total of 256 natural suffixes and 40 bilingual retrieval prompts. Rank zero recomputes the complete development aggregate. Seven ranks release their models and wait on a CPU Gloo barrier. Rank zero alone measures the five fixed serving cells with BF16 autocast, one warmup and five synchronized repeats. The same plan and model apply to both operations. The worker separately verifies the terminal scores, while `finalist_dev.bridge` keeps its registered automatic terminal metric.

Charge **all eight allocated H100s** for the entire allocation, including the idle peers during serving. The index reports eight times elapsed worker hours through entry publication and separately eight times the measured profiling interval. The latter is included in the former. Job startup, final receipt validation and teardown make scheduler bills distinct. Keep scheduler costs authoritative. The single-rank request-cost metric measures one active serving GPU.

## Independent readback on CPU

Record the printed `complete_sha256` externally as `COMPLETE_SHA`. Verify with the same approved code, without checkpoint, training store or development panel access.

```sh
python -m finalist_worker verify \
  --plan "$PLAN_DIR/plan.json" --expected "$PLAN_SHA" \
  --out "$RESULT_DIR" --receipt "$COMPLETE_SHA"
```

The verifier checks the exact file set and externally committed digests. It recomputes aggregates from all rank shards, verifies suffix and probe alignment across checkpoints, and rebuilds the timing summaries and allocation totals. In Python call `finalist_worker.evidence.verify(plan_path, expected=plan_sha, out=result_dir, receipt=complete_sha)`. The returned `arms[name]` has `serving`, `terminal_rescore` and, when distinct, `rescore`. Pass `serving` and any earlier `rescore` to the development bridge after the separate clock and receipt checks.

The private result directory contains `measurement-NNN.json` with per-case scores, hashes and timing samples, `index.json` with recomputed aggregates and `complete.json` with the file commitments. Keep **all** of these private. Files are created exclusively with mode 0600 under a new mode-0700 directory. Put launch logs elsewhere. Extra files, links, partial output and stale commitments cause verification failure. Hardware execution and authority still require independent operations receipts.

## Synthetic checks

```sh
python -m pytest -q experiments/icml2027/finalist_worker/tests
```

The tests use a concurrent eight-rank mock, a tiny CPU model for the frozen checkpoint loader, and fabricated development and timing records. They cover shared terminal identity, ordering and source mismatches, private output modes, and tampering with scores, hardware, memory and costs.

### Scheduler handoff

Place the verified plan in the controller's private locks directory under the measurement ID, as `locks/ID/plan.json`. The admission specification uses kind `score`, phase `evaluate`, ID `score-finalists` or a distinct suffix, and `finalist_plan` equal to the file SHA-256. Set `language` and `oracle` to false. The worker unconditionally performs the full authorized development rescore. Keep the other score flags off. Pass one ordered list of unique `results/ARM/step-NNNNNN.pt` references from the plan. The trainer must be closed and the 2,048-step payload must be present for each arm. The worker and scheduler charge all eight accelerators even when one is timing generation.

## Validate individual outcomes before averaging

The [evidence reader](evidence.py) checks both context lengths on each development document before aggregating. It rejects missing metrics, negative or nonfinite losses, accuracies outside the unit interval and nonbinary trial outcomes even when invalid observations cancel out in a mean. Research models include a background measurement. Causal controls need no masked loss. A diffusion decoder does.

The [handoff](../phase_c_handoff/README.md) uses the reviewed score release for every member of a cohort. Rebuild the plan if the worker changes before admission. Do not splice two worker revisions into one score packet.
