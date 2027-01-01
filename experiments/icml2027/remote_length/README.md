# Measuring the effect of remote matches without new model inference

**At 10B training positions, the sparse predictor helped on average.** On the
[262K neural base](TABLES.md) it saved 0.24792 nats per target [0.08254, 0.48668]
relative to the neural scores alone. The gain over the local index was
0.09533 [0.00003, 0.28385]. The gain over an exchanged opening was
0.08222 [−0.02666, 0.28081]. The second interval includes zero, so the
registered rule does not establish a benefit from the opening itself.

The dynamic choice reduced the largest observed per-history loss increase
relative to the local index from 0.01824 to 0.00267. Twenty of forty histories
still scored worse under the dynamic rule. Its gain over an equal blend was
uncertain. The [aggregate](trained-11778.json) reproduced byte for byte on
a second independent pass over the archived observations.

[Fixed protocol](DESIGN.md) · [One-index algorithm](../dual_history/README.md) · [Paired training measurements](../remote_endpoint/README.md) · [Independent likelihood reconstruction](../remote_length_stats/__init__.py)

The original development measurement asks whether the final checkpoint benefits from seeing more context. This follow-up holds the neural scores identical while changing the history available to a sparse index. First use the 262,144-token neural scores. Then repeat with the 524,288-token scores. A gain in either analysis concerns the index, which is external to the neural weights.

For each target, the predictor makes one posting lookup. It recovers the buffer control by dropping inadmissible keys, shortening partial matches and repeating ranking. It may abstain. The verifier separately rescans every prefix, authenticates the original inputs and per-target likelihoods, and checks each cumulative log likelihood. Replacing the first 258,048 positions keeps every buffered posting and the last 266,240 positions identical. The `active_remote` count includes a target whenever a winning full posting has a successor in the replaced region. A changed match length can affect ranking without the successor lying in that region. Counts of distribution changes use normalized successor votes. The one-bit bound applies to a whole recipient trajectory. The first and later slot results are diagnostic subsets.

The input consists of 40 constructed English and Chinese histories reused in development. Sparse continuation scores on these texts cannot establish unseen-document reasoning or the efficiency of the neural model. The static length blend is a required control. Both priors restart at the first scored token.

## Reproduce generated checks

Use the experiment directory with CPU-only visibility, one thread and the [historical environment](../historical_reader/README.md).

```sh
python -B -m pytest -q -p no:cacheprovider --import-mode=importlib \
  remote_length/tests remote_length_stats/tests remote_endpoint/tests \
  dual_history/tests dual_history_stats/tests
```

## Reuse an eligible completed archive

First verify the [original replay](../remote_endpoint/README.md) with the witnessed final receipt. Its aggregate must reside at `remote_endpoint/evidence/step-11778.json`. Supply its independent SHA-256 as `$EVIDENCE_SHA`. The following command is read-only and has no collection mode. It rejects missing pairs, mismatched eligible checkpoints, incomplete gates, a different aggregate or changed development inputs.

```sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m","remote_length.run",*sys.argv[1:]])' \
    --root "$ROUND_FOUR" --pilot "$PILOT" --private "$ARCHIVE" \
    --pins "$BOUNDARY_11650" "$BOUNDARY_11778" \
    --checkpoint "$F2_11778_SHA256" --chain "$FINAL_F2_CHAIN" \
    --receipt "$FINAL_RECEIPT" --expected "$EVIDENCE_SHA"
```

## Verify the public result

From the experiment directory with the repository on the module path, run

```sh
python -BS remote_length/report.py --sha256 480779cba07bfcf9568206855077a24ead999e1c0180ebe42eefb02f90092cd5 | cmp - remote_length/TABLES.md
```

This checks the original 10B evidence, per-language and per-slot averages,
risk accounting, match counts and both decisions. The private replay above
recomputes posting choices and intervals.
