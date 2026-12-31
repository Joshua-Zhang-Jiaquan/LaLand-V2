# Round four development gate replay

The [live scorer](../cycle_four/long_eval.py) measures an extra 131,072-token probe after a successful 65K or 262K primary check. Its retrospective references trust the saved promotion flag. A missing probe file can therefore go unnoticed during later reads.

This offline check reconstructs each decision using the registered development records. It verifies the 236-document step-128 and 16K panels against the same initial ticket. It then switches to the 256-document original-panel anchor produced at step 8,834. At every subsequent boundary it rechecks the original development comparisons, matching stream suffixes, repeated probes, the extra 131K scores when due, credited positions and checkpoint metadata. It rejects a disagreement between the recomputed result and the recorded promotion or hold. A valid hold returns a nonzero exit code.

## Independent use

Run from the repository root. Provide the result directory of one arm, its initial 120-update ticket and the independently recorded dispatch review digest. Use the digest of the canonical JSON, as emitted by the dispatch preview. Wait until the relevant checkpoint and report have been published.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m cycle_four_audit --out "$OUT" --ticket "$TICKET" --expected "$REVIEW" --through 128
python -B -m cycle_four_audit --out "$OUT" --ticket "$TICKET" --expected "$REVIEW" --through 8834 --parent "$CHAIN_128"
```

Record each `chain` digest independently. Step 128 anchors the baseline and emits `passed: null`. Continue with 8,834, 10,882, 11,394, 11,650 and 11,778, supplying the previous digest to `--parent`. The check accepts later in-flight updates beyond the requested prefix. Trust in the first observed copy of each new artifact still requires independent custody.

No scheduler or dataset access is involved. The script reads JSON evidence and does not load model weights. Pair it with the existing checkpoint, scheduler, hardware and spend reviews. It grants no promotion, confirmation access or permission to change the live release.

## Regression checks

```sh
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider experiments/icml2027/cycle_four_audit/tests
```

The synthetic tests include missing and regressed intermediate checks, mismatched panel identities, a changed prior receipt, a shifted stream target, the 15,936-token adjustment and a legitimate hold.

## Full-width operator check on synthetic tokens

[Recorded CPU results](synthetic.json) use random tiny F2 and H2 weights, seed 83 and BF16 autocast. For each width the probe adds a question on a separate branch of the growing prefix. The eight-token key uses reserved IDs absent from filler, making the address intentionally unambiguous. Both readers selected its page at all five widths, including a 524,108-token gap at 524,288. The test checks finite first logits with feedback enabled and disabled, unchanged selected pages, exactly one generated block committed, and rejection of one more block beyond capacity.

The independent reference skips the latest page and the two selected pages when summing the archived K/V writes in FP64. The recorded errors are maxima over components and widths. Each absolute numerator error is divided by the corresponding reference mass to handle cancellation near zero.

| Tiny reader | Relative mass error | Scaled numerator error | 524K carry bytes |
|---|---:|---:|---:|
| F2 | 3.6561e−7 | 2.5104e−8 | 42,092,800 |
| H2 | 5.9034e−7 | 8.4803e−8 | 42,095,104 |

The carry counts active tensor storage, excluding model weights and transient workspaces. It grows with context. These checks establish addressability and arithmetic for this synthetic input only. They provide no trained-model accuracy, general retrieval performance, GPU fit or training throughput evidence.

Run with the same single-thread CPU environment. A different CPU or Torch build can change low-order bits. The numerical check allows a maximum scaled error of 1e−5.

```sh
python -B -m cycle_four_audit.exclusion | cmp - experiments/icml2027/cycle_four_audit/synthetic.json
```
