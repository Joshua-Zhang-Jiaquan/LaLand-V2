# Optimizer rehearsal and replay inputs

The [protocol](OPTIMIZER.md) fixes a restart and a crossover before hardware timing. Two independent runs of the generated CPU workload produced byte-identical [receipts](optimizer_cpu.json). Two independent reconstructions of the 65K packet layout produced byte-identical [schedules](optimizer_plan.json). There is no speed estimate from this rehearsal.

## Numerical coverage

Each of two Gloo ranks ran 60 updates on generated rows. For each architecture, the original unwrapped training function and the four adapter modes each ran two successive updates and repeated the second after restoring the first. Each step used four global 320-token rows, 960 ordinary positions and 11 linked targets. One rank received both ordinary rows. The other received one linked row. They exchanged roles between steps.

| Reader | First objective | Second objective | First norm | Second norm | Exact matches |
|---|---:|---:|---:|---:|---|
| F1 | 4.538411 | 4.543747 | 0.250580 | 0.188492 | 4/4 |
| F2 | 4.538409 | 4.543752 | 0.250436 | 0.188391 | 4/4 |
| H1 | 4.538897 | 4.544020 | 0.235832 | 0.241593 | 4/4 |
| H2 | 4.538897 | 4.544021 | 0.235969 | 0.241902 | 4/4 |

The check covers all reported losses, pre-clip and post-clip gradients, parameters, optimizer moments, step counters, group settings and learning rate. The norms were below one, so the clip executed without reducing any of the gradients. This exercise used small CPU BF16 models and unfused AdamW. It does not establish parity for CUDA, intervention behavior under active clipping, long segments or fused updates.

For each reader the cast optimization registered eight row-local copies over both ranks and the two distinct steps. Leased forward projections numbered 152. Leased replay projections fell from 304 to 152 when inner activations were retained. The native and retain-only modes do not use the lease counters. Zeros in those fields provide no estimate of their full operation counts.

## Actual training metadata

At F2 step 8,954, the next eight optimizer updates use the end of packet 8,835. Packet 8,963 begins within warmup. Steps 8,975 through 9,074 then cover 104,857,600 positions, including 78,643,200 plain labels and 25,090 linked labels. The number of linked labels ranges from 232 to 256 per update. Of 800 rank updates, 437 have two ordinary rows, 326 have one row of each type, and 37 have two linked rows. Timing different subsets of these batches can confound the comparison.

The immutable release manifest starts with `a83bfd5f`. Its 1,063 listed files passed checksum verification. Its source identity starts with `2cf85a50`. The research working tree can have the same schedule with a different identity. In the local comparison the archived `cycle_four/review.py` differed. Using the original release first on the import path reproduced the same plan and matched both pins. The plan reads training metadata only. A genuine restart must additionally validate the checkpoint payload and both token arrays.

## Reproduction

Run the following commands from `experiments/icml2027` with this directory and `../hl-block200` on the Python path. Use fresh output names. The second command requires read access to the registered development run and training manifests.

```sh
python -B -m stream_c4.optimizer_cpu --out "$SCRATCH/optimizer_cpu.json"
python -B -m stream_c4.optimizer_plan --root "$CYCLE_FOUR" --pilot "$PILOT" > "$SCRATCH/optimizer_plan.json"
cmp "$SCRATCH/optimizer_cpu.json" stream_c4/optimizer_cpu.json
cmp "$SCRATCH/optimizer_plan.json" stream_c4/optimizer_plan.json
```

The CPU artifact binds the PyTorch version and operator files. The metadata artifact binds the registration, schedule digest and implementation. Neither command contacts a scheduler, runs a GPU trial or modifies a training file.

## Full-size restore

The [input audit](optimizer_material.json) verified the SHA-256 of the 2,407,285,905-byte checkpoint, both rows files and both read-only token arrays totaling 1,073,741,824 bytes. All four full-size model constructors have 200,693,283 parameters, including 200,526,883 trainable parameters. They expose identical state layouts for 240 model tensors and 237 trainable tensors in two optimizer groups of 68 and 169.

The [CPU restore](optimizer_restore.json) then used the actual production restore path separately for each implementation. All 474 Adam moments were finite, second moments were nonnegative, every step counter was 8,954 and stale gradients were cleared. Typed byte fingerprints of the model, optimizer groups and moments matched across all four modes. Independent processes repeated both reports byte for byte. These runs stopped before the first full-size optimizer update.

To reproduce, use a separately verified, immutable copy of the training release. Put its packages first on the import path and the diagnostic checkout second. Start outside both import roots so a working-directory import cannot override the archive. The scripts reject the wrong source or release digest. Only use the registered training and development stores.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$RELEASE/experiments/icml2027:$RELEASE/experiments/hl-block200:$RELEASE:$REVIEW/experiments/icml2027:$REVIEW/experiments/hl-block200:$REVIEW"
cd "$RELEASE"
sha256sum --check --strict --quiet files.sha256
python -B -m stream_c4.optimizer_material --root "$CYCLE_FOUR" --pilot "$PILOT" | cmp - "$REVIEW/experiments/icml2027/stream_c4/optimizer_material.json"
python -B -m stream_c4.optimizer_restore --root "$CYCLE_FOUR" --pilot "$PILOT" | cmp - "$REVIEW/experiments/icml2027/stream_c4/optimizer_restore.json"
```

## Active clipping

The [training reference](optimizer_reference.json) covers the existing, uninterrupted F2 schedule, steps 8,955 through 9,074. All 120 rates, objective weights, denominators and token cursors matched the replay schedule. **81 of 120** gradient norms exceeded one. The first two were 1.10784 and 1.33206. Both would exercise active clipping in a real restart. The 100 steps after warmup averaged 73,767 positions per second using summed maximum-rank seconds. This is an observational reference for the native model. It cannot be used as the control for a hardware speedup.

To exercise the missing branch in the generated fixture, run an independent stress check. Multiply every trainable parameter's incoming gradient by eight in all five paths before reduction. Preserve the optimizer, the unit clipping threshold and the actual generated losses. Require a norm above one before clipping, a different gradient fingerprint afterward, a clipped norm within 0.000002 of one, all reference comparisons and restart equivalence. Do not apply this artificial multiplier to the registered F2 trial or change the first generated result.

### Active clipping

The generated [clipping check](optimizer_clip.json) passed twice, with byte-identical aggregate receipts. The unmodified fixture remains available above. The incoming multiplier was enabled on CPU only. All 60 update invocations on each of two ranks crossed the unit threshold and finished within 0.000002 of a unit gradient norm. The original update, native adapter, cast sharing, activation retention and combination agreed, including restoration of the first update and repetition of the second.

| Reader | First pre-clip norm | Second pre-clip norm |
|---|---:|---:|
| F1 | 2.004642 | 1.507937 |
| F2 | 2.003484 | 1.507150 |
| H1 | 1.886652 | 1.932642 |
| H2 | 1.887755 | 1.935171 |

To repeat with one CPU thread, run `python -B -m stream_c4.optimizer_clip` from the experiment root. Compare the final JSON object to the checked-in receipt. Gloo may emit rank diagnostics before the JSON. This synthetic test cannot establish production NCCL or fused optimizer behavior.

### Hardware comparison readiness

The [comparison interface](DEVICE.md) now validates a restricted training-only restore, both counterbalanced orders, the 8,956 state at the end of the second update, overlapping timings, board identities and independent telemetry coverage. The local training-only loader reproduced all 120 registered update layouts against the original release without performing a training step. GPU parity, memory and speed remain unmeasured.
