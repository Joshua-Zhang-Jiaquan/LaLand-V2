# 16K vocabulary projection and backward replay

The 200M screens retain a large FP32 log-probability matrix for every selected CE chunk. This experiment retains the original BF16 scores and reconstructs the native FP32 derivative in row tiles. The model, objective and training worker remain unchanged. There is no scheduling or data interface.

**Decision so far.** Test this approach on H100s only after a separate qualification decision. The CPU fixtures agree exactly on their tested loss and gradient values. The reduction in repeated matrix work is small enough that additional reductions, sparse writes and kernel launch overhead could erase it. We have no H100 speed or memory result for the candidate.

## What the published profiles establish

[CPU report and source digests](cpu_report.json) use the public [S17 lexical screen](../../../results/icml2027/screens/s17-lexical-s42.json), [S21 local state screen](../../../results/icml2027/screens/s21-local-s42.json), [S08 pointer screen](../../../results/icml2027/screens/s08-pointer-s42.json) and [independent matrix audit](../../../results/icml2027/screens/matrix-audit.json). These are the aggregate files available at commit `858820b`. The profiles time updates 21–120. The matrix counter samples update 2.

| Eight-H100 baseline | Positions/s | NVML busy | Board use | Logical matrix TFLOP/s per card | CE projection share |
|---|---:|---:|---:|---:|---:|
| S17 | 421,739 | 99.36% | 90.84% | 62.18 | 18.66% |
| S21 | 410,460 | 98.37% | 90.57% | 60.99 | 18.85% |

NVML activity reports the fraction of sampled time with a running kernel. Board use reports memory capacity occupied. Neither reveals tensor-core efficiency, HBM traffic, time spent waiting inside a kernel or the cost of a particular operator. The matrix rate combines one sample's logical arithmetic with subsequent measured throughput. The projection shares include checkpoint replay and both gradient contractions. Only timing on the target hardware can establish whether this operator limits throughput.

[The independent reconstruction](projection.py) counts the original 20 encoder and eight decoder layers, 12 retained encoder layers, length-adjusted reads, fixed lexical lookup, tied projection and copy head. One selected vocabulary target adds `2 × 256 × (640 + 248070) = 127339520` forward matrix operations. Subtracting the rest of the model from the sample determines `3 × targets + replayed_targets`. The resulting totals are 906,068 for S17 and 922,452 for S21.

The two-round 160-wide local state module adds 5,226,240 matrix operations per physical position, including backward. A CPU dispatch trace of the actual module on one synthetic 32-position block counted 55,746,560 forward and 111,493,120 backward operations, matching this figure. The measured matrix difference between screens is 9,205,600 per position. The residual 3,979,360 equals the arithmetic for two extra 1,024-target projections per card on average. This decomposition does not assign wall time to either effect.

## Conditional memory model

The following estimates assume S17 and S21 score the same 246,997 targets in update 2 as S08, consistent with the shared seed, masks, objective and row placement. The published S17 and S21 rates alone cannot determine separate target and replay counts. Under that assumption, the arithmetic gives 165,077 replayed targets for S17 and 181,461 for S21 across all eight ranks. Actual retention is dynamic and can differ by rank or step.

| Equal or lower score payload per GPU | S17 | S21 |
|---|---:|---:|
| Original retained full-chunk equivalents | 10 | 8 |
| Original FP32 score payload | 9.46 GiB | 7.57 GiB |
| Proposed retained chunks | 19 | 15 |
| BF16 scores and two FP32 scalars per row | 8.99 GiB | 7.10 GiB |
| Projected replayed targets across ranks | 91,349 | 124,117 |
| Displaced total sampled matrix work | 1.52% | 1.17% |
| Displaced logical dense NLL gradient initialization | 15.73 GiB | 12.42 GiB |

At 1,024 rows and 248,070 classes, one FP32 score matrix is 969.02 MiB. Each candidate stores 484.51 MiB of BF16 scores per retained chunk. The anchor variant adds 8 KiB in row scalars. A 128-row FP32 gradient tile is 121.13 MiB. Reusing it saves seven of eight full-tile zero initializations. The count excludes the small writes that clear the preceding targets and install the next ones. It also excludes normalization arithmetic and reads, optimizer buffers, other model activations, allocator fragmentation and workspaces. The whole model can therefore peak above this estimate. Measuring HBM transfers requires a device profiler.

## Candidate implementations

[buffered.py](buffered.py) exposes `chunks(model, hidden, labels, retained_chunks=..., mode=..., tile=128)` for an isolated synthetic head. The default `original` calls the frozen CE method. A fixed prefix of chunks is retained and all subsequent chunks use the original complete projection checkpoint. No allocator-dependent branch is introduced during replay. The original FP32 master embedding keeps a separate BF16-to-FP32 derivative cast per chunk. The shared BF16 forward table, tied projection, arbitrary upstream weights and copy-head mixture are preserved.

* `native` stores unmodified BF16 logits. Backward repeats the native FP32 log-softmax over full-vocabulary rows in each tile. This is the conservative implementation.
* `anchor` also stores each row's maximum score and the FP32 log probability at that maximum. For kernels that subtract the row maximum before the log normalization, the full row can be reconstructed as `(float(score) - maximum) + log_probability_at_maximum`. Two ordered operations preserve rounding on the CPU fixtures. Reassociation or a backend-specific normalization order can break this property.
* `fused_anchor` implements that reconstruction in [one Triton kernel per tile](anchored.py). Only Triton's CPU interpreter has been checked. The derivative still uses the ATen log-softmax backward operator. No approximate exponential or class sampling is used.

The derivative buffer starts at zero. Each tile clears the previous target entry per row and writes the signed upstream derivative at the new target. A shorter final tile only uses its valid rows. The native derivative receives the same one-hot NLL adjoint regardless of how the copy head changes its magnitude. Each tile's result is cast back into the original BF16 score layout before the matrix gradients. Inputs are contiguous BF16 logits and int64 targets with the standard ignore index of −100. This experiment targets first-order, unreduced, unweighted class CE. Training weights remain upstream. It does not implement class weights, smoothed labels or higher derivatives.

An algebraic shortcut using `exp(log_probability) × upstream` followed by a target subtraction changed 377 of 1,984,560 BF16 derivatives on this CPU. Its maximum absolute discrepancy was 1.86 × 10⁻⁹. The shortcut remains a diagnostic only.

## CPU evidence

The [independent ATen observer](trace.py) uses weak storage references and deduplicates saved score tensors. With 256 rows, 4,097 classes and 32-row tiles, unique retained dense score storage fell from 4,195,328 to 2,097,664 bytes. The visible peak across dense score-shaped ATen outputs fell from 12,585,984 to 10,488,320 bytes. These measurements exclude small summaries, unrelated tensors, hidden kernel workspaces and allocator overhead.

In the tiny tied head with 167 targets, changing retention from two to four 32-row chunks reduced projection replay from 103 to 39 rows. The reported forward and backward matrix counts remained identical. Bitwise checks cover hidden derivatives, both FP32 masters, signed upstream gradients, repeated and ignored targets, tail tiles, empty inputs, pointer duplicates and missing pages. The large-vocabulary fixtures use a handful of CPU rows.

From the merged repository root, run the following with no GPU visible.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -m vocab_probe
python -m pytest -q -p no:cacheprovider experiments/icml2027/vocab_probe/tests
```

Use `python -m vocab_probe --synthetic-only` when the four public aggregates are absent. The test for `fused_anchor` uses a separate CPU process with `TRITON_INTERPRET=1` and is skipped if Triton is unavailable. The committed report is specific to the recorded PyTorch build. ATen dispatch and rounding can change across releases.

## Proposed H100 go/no-go experiment

1. **Operator correctness.** Use one authorized eight-H100 node with fixed per-rank seeds, synthetic inputs only, identical 248,070-column logits, and the original 256-wide tied embedding. Exercise 1, 31, 127, 128, 129, 1,023 and 1,024 rows. Include repeated target IDs, competing maxima, inactive pointer support, nonuniform signed weights, nearly saturated and ordinary logits. Compare every FP32 loss, BF16 logit derivative, hidden gradient, tied FP32 master gradient and copy-head gradient. Include a native repeat to expose baseline nondeterminism. Require finite values and bitwise equality. Reject an inconsistent branch immediately. Repeat the same checks on the deployed compiler and framework build.
2. **Operator timing.** For passing variants compare 64-, 128- and 256-row tiles at identical retained counts, then compare under the equal-payload scenarios above. Use representative per-rank target counts including a short last chunk. Time the entire head forward and backward, including any max reduction, casts, reconstruction and sparse writes. Warm up compilation separately. For each configuration collect 20 warmups and 100 synchronized pairs, alternating baseline-first and candidate-first order. Keep raw timing samples private and publish aggregate rank maxima, allocator peaks and replay counts. Inspect short profiler ranges outside the measured loop. Record native matrix work, actual CE kernel time, DRAM bytes and tensor-core activity separately.
3. **Isolated full update.** Only after the operator checks and a separate approval, replay the same frozen S17 and S21 starting states in a disposable qualification release. Preserve all masks, physical rows, optimizer state, learning rate, pointer logic, checkpoint policy and the original 16K precision. Compare a traced update against clean replay and verify all clipped gradients and AdamW states. Count actual retained and replayed targets per rank. Recheck the peak during the highest-target and shortest-tail cases. Leave all historical and active workers untouched.
4. **Decision.** Reject nonfinite or changed numerical results, OOM, any peak board estimate at or above 96.8%, failure of the original replay checks or a memory regression. For each arm independently require at least 2% higher full-update positions/s and a positive lower bound from 10,000 paired block-bootstrap resamples of the 100 rank-maximum intervals with 10-pair blocks. Repeat on a second independent allocation before proposing adoption. If the confidence interval crosses zero or the extra reconstruction erases the gain, keep the original path. No automatic deployment follows a positive measurement.
