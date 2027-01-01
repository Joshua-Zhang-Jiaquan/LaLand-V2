# Paired measurements for fixed-width state students

This read-only comparison accepts one student, one width and a chronological pair of native and [state_device](../state_device) receipts. **Only synthetic metadata has been exercised.** The current worker lacks the per-rank observations required here. There is no worker modification, hardware measurement or training approval in this package.

[State review](../state_review) remains responsible for admission, source identity, the teacher, strict payload and cursor checks. [State profiles](../state_profiles) and [state trace](../state_trace) verify the existing execution, profile and restart receipts. This comparison adds same-device pairing, ordered input commitments, full-state equality at selected boundaries, per-rank memory and matched timing uncertainty. A single aggregate training log cannot supply these checks.

## Scope and invocation

Run from `experiments/icml2027` with one CPU thread. Supply three independently witnessed SHA256 digests in plan, first worker, second worker order. They cover canonical JSON using sorted keys, compact separators, default ASCII escaping and finite numbers. The CLI rejects repeated fields. Keep the private inputs outside the checkout.

```sh
python -BS -m unittest discover -s state_measure/tests -v
python -BS -m state_measure --plan "$PLAN" --first "$FIRST" --second "$SECOND" \
  --pins "$PLAN_PIN" "$FIRST_PIN" "$SECOND_PIN"
```

The equivalent API is `state_measure.compare(plan, first, second, pins=(p, f, s))`. All three inputs are dictionaries. The result contains aggregates only. Use [the generated fixture](tests/test_pair.py) as a complete schema example. Missing, partial or structurally inconsistent evidence raises `ValueError`. Retain failed trials separately, including OOMs and elapsed costs.

| Width | Parent step | First credit | Last credit | Updates per packet |
|---:|---:|---:|---:|---:|
| 131,072 | 10,882 | 10,883 | 11,002 | 64 |
| 262,144 | 11,394 | 11,395 | 11,514 | 32 |
| 524,288 | 11,650 | 11,651 | 11,770 | 16 |

Both modes start from the same authenticated previous-width checkpoint, with fresh instances bound to the new width. Preserve seed 42, the full 10B learning-rate horizon, uncached BF16 autocast with FP32 weights, teacher generation, global loss denominators, serial row order, clipping, fused AdamW and fixed DDP layout. Only the student implementation changes. No credit or advancement in the actual training run follows from this measurement.

## Records for a future worker

* The plan binds `kind` (synthetic or worker), `order` (native and state_device in either order), `identity`, `initial` and `sampler`. Freeze it before running either mode. Independently authenticate the plan and both completed receipts. Hashes ensure integrity relative to those witnesses. This module cannot authenticate hardware, scheduler, worker behavior, checkpoint contents or the external review on its own.
* Both workers report their observed `identity`. Match the settings in `spec(arm, width)` against live P1, P2, D1 or D2 objects and the [registered recipe](../state_loop/recipe.py). Also bind SHA256 values for allocation, release, software, fixed recipe, model config, parent checkpoint, frozen teacher state and prior review. Use the ordered [hardware schema](../vocab_qualify/verify.py) for eight unique full SM90 GPUs on one node. Retain hashed UUIDs, software, precision flags and actual byte capacities. Use the device prefix `NVIDIA H100` for worker receipts and `mock H100` for generated fixtures.
* For `sampler`, independently hash the ordered list of 120 arrays `[step,tokens,packet,begin,[[inputs,labels],...]]`. The final array is in rank order. Packet is its opening step and begin is the first zero-based row offset. Each `inputs` is a unique digest binding the verified packet release, address, two ordered members, seeds, IDs, masks and target offsets. Derive it independently before the comparison and check against the actual row stream outside timing. Each `labels` has two integers in local row order, zero for an ordinary row and the number of supervised answer tokens for a linked row.
* Each receipt contains the plan digest, mode, identity, start and end Unix nanoseconds, monotonic duration in nanoseconds, and the frozen teacher fingerprint after the run. Its `loaded` array binds both reads of the parent checkpoint. `initial` and `reset` must reproduce the witnessed full weights, optimizer groups and AdamW moments after each load. Use [typed state fingerprints](../stream_update/state.py) after checking all 237 trainable tensor counters. Require consensus across ranks. Include clipped gradients after updates. Clear stale gradients after a restore and fingerprint the restored groups before setting the next learning rate.
* Follow [native replay order](../cycle_four/replay.py). Execute two discarded opening probes, restore the parent, credit update one and save it, trace update two, reload update one and credit updates two through 120. Include the saved and loaded SHA256 and restored state in `snapshot`. Require a new post-update state at credits one, two and 120. Collect full state for both probes, the trace and these three credits. For the same six events supply each rank's `sample` digest covering the 11,523 [qualification values](../training/qualification.py) and 3,762 clipped gradient values from the same stride. Other events carry null state and sample.
* Record each of the 123 events with kind, step, tokens, packet, begin, width, batch, packed, learning rate, scalar scores, answer count, seconds, physical throughput, elapsed nanoseconds, state and eight ordered workers. The [objective](../training/objective.py) uses 0.95 times mean ordinary CE, 0.05 times mean answer CE and 0.01 times the per-row teacher loss. Record the unclipped gradient norm, background and zero router loss too.
* Record each rank, UUID digest, local seconds, memory, labels, input digest, sample and observed work. Members are rank and rank + 8 with seeds `42 + 64 * step + member`. Only the second backward synchronizes. Count teacher positions, CE targets and original nonempty and empty projection tiles. The [packet builder](../../hl-block200/build.py) and [link generator](../../hl-block200/links.py) put all sixteen answers in the final 2,048 positions. All previous 4,096-position cuts of a linked row are empty. Four linked rows can land on uneven ranks. Check candidate lease counter sums and derivative witness deltas as shown in [the verifier](./__init__.py). Native candidate counters are null.

## Clocks, memory and interpretation

Time from the synchronized update start through device synchronization after AdamW. Include planning, transfers, teacher execution, both student rows, DDP and clipping. Record the slowest rank as global seconds. Sample monotonic elapsed time since worker entry after collecting rank times. Time between credits 20 and 120 captures window overhead. Complete worker time also includes setup, warmup, probes, trace, restores, fingerprints and teardown. Worker H100-hours exclude allocation gaps, other attempts and external overhead. Reconcile billing separately.

Reset memory peaks for every update. Supply allocated, active (`active_bytes.all.peak`) and reserved peaks, current reserved bytes, end-of-update board bytes used and optional GPU busy fraction. Board peak is an estimate using peak reserved plus positive end-use excess over current reserved. Minimum headroom uses the corresponding rank capacity. The all-update flag requires the 94.7% allocator cap and board estimate below 96.8% on every update, including probes. Missing busy samples suppress the mean. External spikes, loads and between-update peaks can escape this observation. Positive active peak change means more candidate memory.

Only credits 21 through 120 enter throughput. Count physical positions and actual supervised CE targets separately. The candidate/native rate ratio equals summed native seconds divided by summed candidate seconds. The [paired block bootstrap](../vocab_qualify/verify.py) resamples ten aligned ten-update blocks 10,000 times with seed 20271229. Its percentile interval describes timing variation within this pair. Serial correlation beyond one block, thermal drift and run order remain possible. Repeat with reversed order on a separately witnessed allocation before interpreting a hardware difference.

Discrepancies remain visible even with valid timings. Compare the two probes and trace against their credits within each mode and all credited updates across modes. Report maximum scalar differences and fractions of the native scalar replay tolerance. Hash mismatches identify differing states without estimating tensor error magnitudes. Exact agreement covers only observed boundaries and scores. Treat timings with drift or memory violations as diagnostics. The verifier always returns `approved=false`.

For both real and generated pairs, require separate hashes for the starting checkpoint and each mode's first saved snapshot. The [controller audit](../state_receipts/README.md) binds the unclocked bodies, replay samples, first credits and instrumented execution to the timing receipts. The basic timing check alone does not authenticate the outside controller evidence.
