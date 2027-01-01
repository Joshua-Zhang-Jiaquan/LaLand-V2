# Replay frozen P2 transfer diagnostics

**[Results](TABLES.md)** · [Aggregate JSON](result.json)

Moving both values together preserved 178/192 greedy answers on the
replica layouts. Moving the two values to different slots dropped that to
96/192 and increased loss on all 12 layouts. The classifier still reached
171/192 with unfamiliar value IDs and 146/192 with familiar distractors.
These are 96-way classifiers on synthetic four-record questions. The model
and classifier have no access to the transfer labels during fitting.

The archived manifest covers 480 groups of four inputs. The first
capture stopped at 312 groups under the shared CPU memory limit. The
[resumable collector](../transfer_progress/README.md) ran the full capture
from the beginning. Two independent reconstructions from those same
private arrays produced byte-identical aggregates. To verify the saved
report with the witnessed pins, run

```bash
python -BS -m neural_views.table neural_views/result.json --sha256 c8dde502007f9a7550ccebaf0f1dad3edf7de78340b6ec8152a2cbd682ad0da4 --capture dea0ae7c7956d625683b95c34f19929f13154c7c941c3bc7b937a730fca85d87 | cmp - neural_views/TABLES.md
```

The [registered comparison](DESIGN.md) uses the eight classifiers from
[neural_pairs](../neural_pairs/README.md) on two previously examined
sets of synthetic layouts. The primary result uses the replica layouts.
A positive split minus common NLL means that moving the two values to
different slots made predictions worse.

## Verify the public aggregate

From `experiments/icml2027`, supply the aggregate file, its independently
witnessed SHA-256 and the independently retained SHA-256 of the private
transfer manifest. Verification itself reads only public files.

```bash
python -BS -m unittest discover -s neural_views/tests
python -BS -m neural_views.table "$RESULT" \
  --sha256 "$RESULT_PIN" --capture "$TRANSFER_PIN"
```

The standard-library verifier checks the protocol and parent digests,
all eight coefficient fingerprints, coverage, vocabulary scores, counts
of changes at fixed archive, contrast directions, paired means and
decision bits. It validates the consistency of interval endpoints and
layout signs. Individual predictions and the 10,000 whole-layout draws
cannot be recovered from the aggregate. Near counts can overlap positive
or negative differences because the sign check uses zero exactly.

## Reproduce from authenticated features

The separate numerical scorer requires NumPy and the authenticated
[training capture](../frozen_pairs/README.md) and
[transfer capture](../frozen_transfer/README.md). Keep those inputs private.
Use `REPLAY` for a separate output file.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m neural_views --training "$TRAINING" --transfer "$TRANSFER" \
  --sha256 "$TRANSFER_PIN" > "$REPLAY"
cmp "$REPLAY" "$RESULT"
```

The scorer rebuilds whitening, scales and readouts using only the 768
fitting examples. It checks the original fingerprints before transfer,
tests each prediction alone and under permutation, and checks the heads
again after scoring. Matching the numerical environment matters for exact
digests. The registered decision concerns the fixed aligned readout.
The two namespace estimates remain separate and pointwise. Neither is
an independent language benchmark or evidence for a decoder upgrade.
