# Greedy decoding with a block-local KV cache

`Incremental(reader.eval())` is an opt-in inference view for the aligned causal reader. It shares all weights. The original training path, sampling, first-score diagnostics and checkpoint format stay unchanged. No sealed data are needed.

The original decoder repeats all 32 body positions for each emitted token. For a new block the view evaluates 32 body positions per layer in total, down from 1,024. Compute one immutable plan, retrieve once, and append the previous local keys and values to each layer's exact attention. Preserve absolute rotary positions, the original count correction, the linear background and its exclusion of the two retrieved pages. When a prefix ends inside a block, prefill through the first unknown slot with one shifted causal call. Commit exactly once when all 32 tokens are clean. Discard all layer caches at that boundary. A partial request via `decode(..., stop=n)` cannot commit.

Every output still uses its own alignment, relative-position terms, copy gate and vocabulary projection. The scratch allocation includes a copy of the selected history at every decoder layer. It scales with batch and decoder depth, independently of prompt length. The underlying archive still grows with context. A count of scratch bytes does not measure peak memory. Changing the number of rows in a matrix product can change BF16 rounding and in turn greedy decisions. Require per-slot numerical review before considering an alternative backend for comparison.

## Paired synthetic check at step 128

One thread, CPU BF16 prepared replica, 1,024 input IDs, 32 new tokens including a clean commit. The timer excludes loading, replica preparation and prompt prefill. Both implementations used the same weights and immutable prefix. Each received one warmup and four timed trials, alternating the order. The table reports the ratio of medians, with median wall seconds in parentheses for native then cached execution. The host was shared. This is an engineering diagnostic only.

| Reader | Batch 1 | Batch 8 | Scratch at batch 8 |
|---|---:|---:|---:|
| F1 | 1.31× (3.035, 2.321) | 3.14× (10.422, 3.323) | 8.64 MiB |
| F2 | 1.35× (2.959, 2.195) | 3.45× (10.489, 3.044) | 8.64 MiB |
| H1 | 1.20× (1.267, 1.059) | 2.17× (3.744, 1.723) | 2.47 MiB |
| H2 | 1.19× (1.228, 1.036) | 2.00× (3.284, 1.642) | 2.47 MiB |

All 1,152 decisions, selected pages and sampled carry fields agreed. Compared with a single clamped full-block pass on the same generated sequences, worst absolute score difference was 0.06432 or less and worst total variation was below 0.00356. The [measurements](cpu_step128.json) contain all repeated times, payload hashes and agreement diagnostics. They cover one synthetic fixture per batch and reader. Training performance, application throughput, H100 timings, long-context effectiveness and comparison against another model require separate evidence.

## Reproduction

Use the source paths in the project instructions and a trusted checkpoint hash. Keep the adjacent verified JSON sidecar. No scheduler access is needed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/icml2027/incremental_ar/tests
python -B -m incremental_ar.probe --checkpoint "$CHECKPOINT" --expected "$PAYLOAD" \
  --device cpu --length 1024 --batch 1 8 --repeats 4
```

Recheck output agreement at every new checkpoint and compute backend. A disagreement is recorded and disqualifies that timing. Report one-shot cache construction and full serving costs separately. The experiment does not authorize changing a registered scorer.
