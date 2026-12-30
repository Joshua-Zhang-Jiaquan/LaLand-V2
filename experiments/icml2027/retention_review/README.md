# Checkpoint storage across the research plan

This read-only projection fixes the [21-screen milestone](../../../results/icml2027/qualification/retention-21.json). Six objective comparisons and 15 matrix entries had closed. The remaining 17 include any partially completed runs at that time. The projection charges their full future footprint from an empty run directory. Exclude already written bytes for those runs when comparing with a later free-space measurement.

## Accounting

Build all 32 pairs of 200M and 1B recipes on PyTorch's meta device. Count distinct FP32 weights, persistent buffers and both AdamW moments plus a scalar step for each trainable tensor that has received a gradient. The [accounting routine](../transfer_readiness/capacity.py) charges one complete resumable copy per save across eight DDP ranks. A 200M save uses 2.23–2.24 GiB of tensor storage and a 1B save uses 11.30–11.33 GiB. Real files also include serialization overhead.

* The fixed scenario charges steps 128 and 512 for pending screens and 12 additional [continuation grid](../nomination/monitor.py) saves per finalist. It includes no duplicate copy at step 512.
* Each 10B run has 22 distinct planned pins. They include two early steps and the first, replay, profile and boundary steps at all five lengths. Combined with the regular 128-update cadence, this entails 112 scheduled writes per run. Pruning changes live occupancy after publication. It does not eliminate writes.
* Each paired comparison uses one repeated-state and one single-pass model. We count all 207 pairings before eligibility checks. For four finalists we additionally require distinct alternatives within both groups. Each paired topology is carried through three 200M seeds and one 1B seed. Minima and maxima are taken over internally consistent combinations. No score enters the calculation.
* The illustrative scenario keeps two extra files per pending screen, one extra per continuation and four extra per full run to explore clock, best and recovery retention. Real pauses, selection events and overlaps may change these counts. This scenario supplies no upper bound.

## Additional payload from the reference point

| Scenario | Pending screens GiB | Continuations GiB | Three 200M pairs GiB | One 1B pair GiB | Total GiB |
|---|---:|---:|---:|---:|---:|
| Two finalists, fixed | 75.92 | 53.59–53.71 | 294.76–295.38 | 497.67–498.44 | 922.06–923.39 |
| Four finalists, fixed | 75.92 | 107.19–107.38 | 294.76–295.38 | 497.67–498.44 | 975.66–977.07 |
| Two finalists, illustrative | 151.84 | 58.06–58.18 | 348.35–349.09 | 588.16–589.07 | 1,146.54–1,148.11 |
| Four finalists, illustrative | 151.84 | 116.12–116.33 | 348.35–349.09 | 588.16–589.07 | 1,204.61–1,206.27 |

The eight full runs alone write 4,034.75–4,041.03 GiB at the fixed cadence. This is cumulative write traffic. With four finalists the illustrative scenario through 200M confirmation occupies 616.32–617.26 GiB. Check the remaining quota, concurrent writers, temporary publications, logs, evaluator outputs, retained pauses and recovery space before committing any subsequent runs. Keep the independent evidence, resume and scientific-comparison pins intact. A storage projection grants no permission to move or remove them.

## Reproduction

Run offline from the repository root. The program does not inspect checkpoints, list storage or submit jobs.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q --import-mode=importlib experiments/icml2027/retention_review
python -m retention_review.forecast | cmp - results/icml2027/qualification/retention-21.json
```

## Optimizer rehearsal

[The separate rehearsal](moments.py) checks 17 published development screens at step 512, using the continuation recipe and the [Phase C custody verifier](../phase_c_intake/README.md). All 17 passed. The [aggregate](../../../results/icml2027/qualification/optimizer-17.json) binds the reports, checkpoint bytes, sidecars and implementation. Its SHA-256 is `16e5336c4f9bf7a07f7fa4c6d386ce41ff2eff904cd391907402b99467c77679`. The set is fixed to the published architecture results at `6405d27`. S33 still lacked scheduler reconciliation, so its provisional result is outside this set.

The verifier reads private development checkpoints on CPU using a memory map. It checks embedded metadata, shapes and dtypes of weights and AdamW moments, step counters, parameter groups, rates, the fixed training recipe and published payload hashes. It does not update parameters, evaluate examples, measure GPU throughput or grant permission to launch. It does not scan every moment value for finiteness.

For the original byte-level result use commit `6157ec6` with the private ledger and results directory and the report list recorded in the aggregate. The current intake also binds the worker preflight, so a replay on the newer code has a different verifier hash.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mapfile -t arms < <(python -c 'import json
for k in json.load(open("results/icml2027/qualification/optimizer-17.json"))["checked"]:
    print("results/icml2027/screens/"+k+".json")')
python -m retention_review.moments --private "$PRIVATE" "${arms[@]/#/$PWD/}" | sha256sum
```

## Space remaining after 23 verified screens

The research volume had **808.75 GiB free** on December 29 at 17:05 UTC. The [balance](../../../results/icml2027/qualification/balance-23.json) reconciles the earlier model inventory with the 17 architecture checkpoints in the rehearsal and six objective runs. It does not need model weights. Because the on-disk S33 endpoint was awaiting scheduler reconciliation, the first view reserves enough space for a repeat. The second view credits the four local snapshots already on disk for storage planning only. The verified count stays at 23 in both views.

| Four finalists | Pending screen tensors | Maximum through 200M confirmation | Space left at that point | Maximum with transfer | Shortfall |
|---|---:|---:|---:|---:|---:|
| Fixed, reserve S33 | 66.98 GiB | 469.74 GiB | 339.01 GiB | 968.13 GiB | 159.38 GiB |
| Fixed, credit S33 | 62.50 GiB | 465.26 GiB | 343.49 GiB | 963.65 GiB | 154.90 GiB |
| Illustrative, reserve S33 | 133.96 GiB | 599.37 GiB | 209.38 GiB | 1,188.38 GiB | 379.63 GiB |
| Illustrative, credit S33 | 125.00 GiB | 590.41 GiB | 218.34 GiB | 1,179.42 GiB | 370.67 GiB |

Each maximum ranges over the original eligible topology classes under the stated count of saves. Real usage may be higher. Even a two-finalist fixed scenario with credit for S33 needs an additional 101.22 GiB for the largest paired payload. Before transfer, remeasure the volume and secure space for both trajectories, simultaneous publications and recovery. The calculation neither authorizes a repeat nor removes any pins.

```bash
python -m retention_review.balance | cmp - results/icml2027/qualification/balance-23.json
```

## Worker startup rehearsal

The [startup check](entry.py) repeated the read-only checks that can run before finalist nomination, using the 17 step-512 checkpoints from the earlier optimizer audit. Both runs verified all 17 payloads, their latest pointers and sidecars, the execution receipts, the two original release trees and 112 data-release receipts. Two recipes also verified the teacher. The observed trainer and cost logs must form a complete 512-update timeline with the final trainer clock in the sidecar and remain unchanged throughout each check. These log hashes describe the current files. A future launch binds raw logs to an independently reviewed operation.

[Aggregate](../../../results/icml2027/qualification/restart-17.json) · [Launch preflight](../phase_c_intake/README.md#check-the-cursor-again-after-queueing)

Run with the environment above, canonical private roots and the unchanged step-512 folders. Two separate processes produced SHA-256 `42f54f0b8d30283b4160a5c8733e53e188283cd6bd29219820b69d629eb063f9`.

```sh
python -m retention_review.entry --private "$PRIVATE" --pilot "$PILOT" \
  | cmp - results/icml2027/qualification/restart-17.json
```

No live attempt, operation approval or retention pins were created. The rehearsal checks the current cursor and has no application to folders already extended beyond step 512. It does not authorize a continuation. The independent approval, retention and queued-attempt checks are exercised separately on synthetic inputs with an inert worker.
