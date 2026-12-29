# Frozen suffix scoring profile at 4K and 16K

This observer compares the [native scorer](../evaluation/development.py) to the [packed scorer](../packed_suffix/README.md) at widths 4, 8, 16 and 31 on one node of eight BF16 H100s. It measures evaluation throughput and numerical discrepancies. Training, generation, retrieval probes, model selection, benchmark exports and the standalone 524K test are outside its scope.

## Registered inputs

Use the four seed-42 research screens in this exact order at step 512, after 268,435,456 positions. S17 and S21 retain H/L. S27 and S28 are flat. S21 and S28 have the two-round deterministic refinement. All use the lexical route and the trained copy head. `protocol.py` checks the registered recipes, architecture configurations, training source, release digest, evaluator, suffix scorers, data inventory and development pins. The [frozen checkpoint loader](../evaluation/score_checkpoint.py) verifies weights and embedded metadata against each sidecar and external digest. Later checkpoints and different releases fail validation.

The input is the original immutable 256-document development panel. Each rank uses two-document batches in the original sharding order with four batches per domain. Take the first 16,384 tokens or its last 4,096, with the same final 256 tokens in either case. All five methods measure all 65,536 suffix targets at each length for each checkpoint. The caller supplies each SHA-256 from independent checkpoint custody. These identities and the private completion receipt must remain available separately.

## Authorized measurement only

Use a fresh private output directory. Preserve logs outside that directory. Admission and scheduling belong to the operator. This program does not submit a job.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
torchrun --standalone --nproc_per_node=8 --module suffix_profile \
  --checkpoint "$S17" "$S21" "$S27" "$S28" \
  --sha256 "$SHA17" "$SHA21" "$SHA27" "$SHA28" \
  --data "$DEVELOPMENT_ROOT" --out "$NEW_PRIVATE"
```

Each input is a `step-000512.pt` file with a matching JSON sidecar. The outer reservation is 90 minutes. The observer honors the earlier of the operator's `STOP_EPOCH` and a local 88-minute limit. Every synchronized checkpoint checks for a stop across ranks. No smaller width, alternate scorer or CPU fallback runs on failure. A caught worker error after directory creation records a private failure marker with phase and method when available. A hard termination can leave no marker. Treat every incomplete or unverifiable directory as a failed measurement.

The native PyTorch CUDA allocator has a hard per-process 70 GiB limit. This excludes the CUDA context, library workspaces outside the allocator and NCCL allocations. Per-call maximum allocated and reserved bytes include the loaded checkpoint, input tensors and any cached reservations. A previous method may affect reserved memory. Board usage is sampled before and after the call. These snapshots cannot establish the board's instantaneous peak.

## Measurement design

* An untimed observation uses the frozen scorer bytecode with private function bindings for loss collection. The original modules remain unchanged. The observer reconstructs the serial first-slot and subsequent clamped token order or the packed gathered order. It checks every target against the input suffix. Raw IDs and predicted IDs are discarded. Each token retains FP32 masked and causal losses, a correctness bit and whether its causal top-1 ID changed relative to native. Changes between two incorrect guesses count even if accuracy stays constant.
* Each rank times one fixed two-document batch per domain, giving 64 timed documents per length. All participants warm each method twice per length. Ten measured orders per domain place each method twice in every execution position and each ordered neighboring pair twice. The same length, domain and trial pair all methods. The timing calls invoke the original uninstrumented entry points. Every returned row is compared with the corresponding untimed observation. A mismatch is visible separately from native-versus-packed drift.
* Timed inputs already reside on the device. The call includes the prefix commit, route, all clamped decoder calls, vocabulary and copy head, row reduction and return to the host. An NCCL collective and device synchronization precede each call. Host timing stops after the final device synchronization. Waiting at the next collective, loading weights, file I/O and the untimed observation are outside the per-call interval.
* Each method has 40 matched node calls and 320 rank durations per length and checkpoint. `node_slowest_rank_ms` takes the maximum rank duration for every synchronized call. `paired_speedup` takes native time divided by packed time on that same trial. `ratio_of_medians` reports a separate ratio. Throughput divides 4,096 scored suffix tokens by the median maximum rank time. This is a compute estimate for an isolated scoring call. It omits inter-call synchronization and has no direct implication for training speed. Warmups affect the memory maxima and repeat checks only. Forty timing observations provide limited resolution for p95 and p99.
* The report exposes mean, mean absolute, tail and worst-case numerical deviations, domain loss changes, first-slot drift, top-1 changes and both directions of accuracy flips. The three absolute-error counts are descriptive. There is no equivalence threshold, winner or automatic replacement of a registered score. The worker clock includes loading and rank output, excluding process startup and final CPU reconstruction. The scheduler is the authority for actual charges.

## Independent CPU replay

Keep the per-rank JSON and binary records private. Each binary file stores the fields in `capture.TRACE` in C order over length, batch, method, document and token. The JSON files include document commitments, slot assignment, scores, complete paired timing records and byte hashes. Obtain the completion digest from the job's independent log. The reader validates all 32 rank pairs, sources, schedule, shape, bounds and aggregate reconstruction before releasing the aggregate. The artifact verifies numerical consistency and integrity under the supplied commitments. It cannot independently reproduce GPU inference, establish actual scheduler times or recover top-1 IDs from the change bits.

```sh
python -m suffix_profile.replay --out "$NEW_PRIVATE" --receipt "$COMPLETE_SHA" \
  --sha256 "$SHA17" "$SHA21" "$SHA27" "$SHA28" --dest "$NEW_REVIEW_JSON"
```

The destination must be a new file outside the private packet. Only the aggregate is eligible for further review. It omits case digests, token-level records, file paths, private checkpoint hashes and prediction IDs.

The generated fixtures exercise all four architectures on CPU tensors, a full synthetic numerical packet, counterbalanced orders, deadline handling, failure records and altered inputs. They provide no H100 speed or checkpoint-quality measurement.

```sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MALLOC_ARENA_MAX=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q -p no:cacheprovider experiments/icml2027/suffix_profile/tests
```
