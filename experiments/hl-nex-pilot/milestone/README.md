# Step 2,000 matched control and recovery

[Review and decision criteria](../../../results/hl-nex-milestone/README.md) · [Run status and results](../../../results/hl-nex-milestone/RUN.md)

These are training-side helpers for the frozen [Nex-N3 pilot trainer](../README.md). Keep the same source fingerprint. The scheduler and private data are external. Both launchers require one allocation with eight H100s. Each must use a fresh output path. All training is BF16 with FP32 scans, seed 42, 128 windows of length 4,096 and a 3,815-step optimizer horizon. The scripts never update the parent checkpoints.

## Matched L-only continuation

[prepare.py](prepare.py) checks both saved manifest digests and the original step-954 foundation. It checks hardware compatibility and creates an isolated import with unchanged weight and optimizer files. The L-only configuration preserves microbatch 16 and matches the H/L minimum bucket width of 128. Its activation retention budget is 32 GiB. The trainer checks all payloads when validating the launch and restoring.

[low.sh](low.sh) scores the retained H/L checkpoint at 2,000 with and without feedback. It runs a probe, a 120-step profile and release checks, then continues the L-only arm from 1,250 through 2,000. The trainer scores steps 1,500, 1,750 and 2,000. A separate document-level pass scores L-only at the primary endpoint. [score.py](score.py) is the same evaluator used for the earlier controls.

```bash
bash low.sh "$NEW_LOW" "$PILOT_ROOT" "$RAW" "$WHEELS" "$EARLIER_CONTROL"
PYTHONPATH="../controls:$PYTHONPATH" python compare2000.py "$NEW_LOW" "$PILOT_ROOT/a06/I/iterative"
```

Run from this directory. The pilot root has the pinned source, importer, store and training attempts. The earlier control root contains the step-1,250 low checkpoint. The comparison reuses the [document bootstrap](../controls/compare.py) and rejects mismatched data, training counters, schedules, sample identities, validation masks and model identities. Compute totals count the matched suffix only and exclude qualification. Retain the earlier 296-step comparison separately.

## Recovery qualification

[recovery.sh](recovery.sh) imports the H/L step-2,000 checkpoint with microbatch 8 and two accumulation rounds. The activation retention budget is 32 GiB. The importer permits only these specific changes to the original H/L recipe and layout, plus a compatible target. [gradient.py](gradient.py) restores both layouts and compares the same step 2,001 in separate disposable model instances. It checks the ordered batch digest across workers, active targets, rates and all rank-zero post-clip gradients after DDP synchronization. Proposed numerical tolerances are 3% relative L2 error and 0.001 absolute CE difference. The original and migrated pre-clip norms are recorded.

```bash
bash recovery.sh "$NEW_RECOVERY" "$PILOT_ROOT" "$RAW" "$WHEELS" "$EARLIER_CONTROL"
```

The trainer's regular probe and profile begin at the foundation. An additional 120 actual continuation updates run from 2,001 through 2,120, crossing the former OOM at 2,032. [verify_replay.py](verify_replay.py) checks all training batches against the store, finite metrics, the 73 GiB board estimate and the complete endpoint payloads. It reports throughput over the final 100 updates. The qualification ends at 2,120. Any longer run must follow the evidence decision.

For CPU tests, set the Python path to the reconstructed trainer, the pilot helper directory containing import1250.py and the controls directory. Run `python -m pytest -q test_milestone.py`. These tests check rejection of gradient, data and training counter mismatches. Hardware qualification is separate.

## How much feedback enters L?

[feedback.py](feedback.py) runs on CPU in FP32. It evaluates full H/L, a disabled gate, a one-slot cyclic shift of the plan and a disabled archive read. Each condition starts with identical fresh state. Disabling the archive leaves the recurrent layers intact. The shift tests slot alignment within each eight-position plan. It does not permute documents.

The script captures L's last early-layer output and first late-layer input. It verifies that their difference is accounted for by the gated projected plan. Only hidden positions predicting active next-token targets enter the RMS calculation. The reported amplitude ratio divides the RMS of the gated plan by the RMS of L's midpoint over those same elements. The ratio is pooled over scored tokens and channels. Macro CE instead gives each domain equal weight. Paired intervals resample documents within each domain. The additional controls are exploratory and share one model and development panel.

Use a dedicated private output directory for each checkpoint. Repeated calls validate and reuse per-window records. Share only the resulting aggregate.

```bash
PYTHONPATH="../controls:$PYTHONPATH" OMP_NUM_THREADS=4 python feedback.py "$CHECKPOINT" "$STORE" "$PRIVATE_OUT"
```
