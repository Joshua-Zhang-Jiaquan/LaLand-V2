# H contribution controls

[Status and estimates](../../../results/hl-nex-controls/README.md) · [Reconstruct the trainer](../README.md) · [Original audit](../../../results/hl-nex-pilot/REVIEW.md)

The main H/L run continues independently. The control uses its own output directory, one node of eight H100 SXM 80 GB workers and priority 4. This is a single-seed pilot on Nex-N3. All metrics below use development data.

## Paired gate intervention

[score.py](score.py) loads the step-1,250 H/L checkpoint and evaluates both conditions with identical batches. The full pass includes feedback. The other pass sets the model's `zero_gate` control, which bypasses the addition of the projected plan to the lower stream. Both start from fresh identical state and draw zero. The code preserves the trainer's length buckets, mask, document offsets, FP32 scan, BF16 autocast and chunked CE. It divides 32 windows among eight workers. Reassembling them must reproduce the stored development macro CE within 0.00001. A further step-1,500 gate comparison is conditional on the live job retaining that checkpoint.

[cpu_score.py](cpu_score.py) performs an independent FP32 check on the same step-1,250 panel with 256-row loss chunks. It stores one private result per window for restartability. Compare deltas **within** each precision. Rounding and kernel choices can move small differences.

## L-only continuation

[prepare.py](prepare.py) verifies the foundation against the paired run, validates the new hardware and imports the unmodified checkpoint payloads into separate storage. [control.sh](control.sh) runs the standard restart probe, 120-update qualification profile, preflight check and training sequence. The control starts at step 954 and replays steps 955–1,250 with the L parameters, AdamW moments, rank RNG state, seed 42, original schedule horizon of 3,815, 128 windows of length 4,096 per update and unchanged L learning rates. The low variant bypasses H and disables its gradients.

Both arms use a minimum bucket width of 256. The L-only run has a 38 GiB activation retention budget and a 54 GiB live-memory threshold for CE caching. The original H/L arm used 46 and 59 GiB. These change recomputation and cache retention. The proposed comparison measures loss at equal training positions and reports observed runtime separately. Probe and profile work is excluded from the training budget.

## Calculate estimates

[compare.py](compare.py) pairs pieces by domain, document, window, offset, mask and active target count. It checks all 296 matched updates for training counters and verifies that both models use the same data manifest, schedule and foundation. All outputs from the commands below go to standard output. The input score directories contain private worker files.

```bash
python compare.py "$out/hl1250"
python compare.py "$out/hl1250" --low-scores "$out/low1250" \
  --hl-train "$pilot/a05/iterative" --low-train "$out/low"
python compare.py "$fp32" --fp32
```

Use the exact reconstructed pilot source with the H/L dependencies. The allocation launcher expects the original private pilot directory with its source, store, training artifacts and import helper, the raw input directory and offline wheels. It is invoked as `bash control.sh NEW_OUTPUT PILOT_ROOT RAW_DIRECTORY WHEEL_DIRECTORY`. This starts a training control in an existing allocation. To run only the CPU checks, expose the reconstructed source through `PYTHONPATH` and run `python -m pytest -q test_score.py test_compare.py` in this directory.

The paired bootstrap resamples whole documents within each domain with replacement, retaining every scored piece of each selected document. Each draw recomputes token-weighted domain CE and the equally weighted mean across domains. The reported intervals use percentiles 2.5 and 97.5 of 10,000 draws, with seed 42. The leave-one-document-out range captures sensitivity to long documents. These intervals quantify variation across sampled documents. Additional seeds would be needed to measure variation across training runs.
