# Do the ordinary blocks that outrank correct linked proposals benefit from copying?

This post hoc diagnostic examines the [frozen training decision](../copy_calibration/DESIGN.md) after the [ordering result](../../../results/icml2027/screens/CALIBRATION.md#why-a-different-cutoff-cannot-rescue-this-score). The original fit labeled every ordinary block negative, including correct continuations. A high-scoring ordinary proposal might predict all four targets, put some mass on them despite a wrong top choice, or take probability away from all four. These possibilities have different implications for the cost of activation.

## Define the groups before checking targets

* Reuse the [ordering replay](../copy_calibration/ordering.py), the two byte-identical fits and the locked selector. Keep the original FP32 top IDs, four-slot eligibility and integer scores. The single decision remains a strict comparison with the saved cutoff.
* On ordinary calibration rows in part-02561 (CAL), keep the highest eligible score per document across eight blocks at 4,096 tokens and eight at 16,384. Resolve ties by shorter context, then earlier block. Count ties and cross-length ties. A document with no eligible proposal has no selected block.
* Independently recover the best complete correct linked score on the original fit and on part-04609 (OUT). Verify the frozen counts, including prior feature collisions. Construct both sets of CAL documents whose maxima strictly exceed each linked peak. Require 56 documents and zero ties at each peak, then require identical membership. Compare those 56 maxima with the remaining 2,372 eligible maxima. These comparisons describe the existing order. They never alter any activation.
* Separately inspect the frozen gate's actual activations on ordinary CAL and OUT rows. Require the authenticated counts of two CAL documents with four activated blocks and four OUT documents with six activated blocks. Report one maximum per active document and every activated block, both pooled and by length. Only activated OUT blocks receive a target audit. The summaries overlap. One document can be active at both lengths.

The reader gets the same protected pair and visible page as before. The selected first page and optional second page are checked against the original selector output. The replay independently verifies the pinned release, row ordering, history pages and preceding 16 tokens before attaching a target. The 32-token blocks share the same clean 256-token suffix at both lengths. For block `b`, counting from zero, score the first four IDs from offset `−256 + 32b`. Each block's own score uses only its prefix. A later prefix can contain an earlier block's targets. Selecting one maximum across the whole document is therefore retrospective. Only the per-block decisions on OUT use a previously fixed cutoff with no later information.

## Interpret the loss columns

Let `p` be the protected neural probability of the correct ID. Let `M` be total copy mass and `A` the sum over all matching lanes after the original normalization. The frozen mixture uses `β = 0.5`. A selected slot changes the negative log likelihood, in nats, by

```text
p′ = (1 − βM)p + βA
Δ  = −ln(1 − βM + βA/p)
Δ ≤ −ln(1 − β(M − A))
```

The inequality follows from `0 < p ≤ 1`. We sum wrong-ID lanes directly for `M − A` to preserve small positive terms. No support tolerance is used. This calculation retains the original learned probability of abstention.

| Slot category | Meaning for the mixture |
|---|---|
| `unsupported_harm`, `A = 0` | Every eligible slot has positive copy mass. Its exact penalty is `−ln(1 − 0.5M)`. |
| `all_mass_correct`, `A = M` | The loss change is nonpositive. |
| `mixed_mass`, `0 < A < M` | The loss can increase or decrease. It depends on the unknown neural probability. |

`four_correct` requires all four top proposals to equal their own clean targets. `support` groups blocks by the number of slots with positive correct mass, from zero through partial (one to three) to full (four). `by_slot` follows target order. `total` pools exactly four slots per included block. `unsupported_penalty_nats` sums the known positive terms only. `ceiling_nats` sums the upper bounds for all selected slots, including the unsupported ones. These sums must not be added together. Both per-selected-slot fields divide by the number of included slots in that summary. The first quantity gives no lower bound on total damage because other slots can improve.

## Reproduce on CPU

Use the same checkout and environment as [the original fit](../copy_calibration/README.md). Set `DATA` and `SELECTOR` to those existing inputs and `OUT` to the absolute private directory containing both fits. The output path must be new, outside the training data and checkout. The runner accepts no packet, threshold, model override, or alternative receipt digest.

```bash
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 15 python -B -m unittest discover -s experiments/icml2027/copy_support/tests
nice -n 15 python -B -m copy_support.diagnostic \
  --data "$DATA" --selector "$SELECTOR" \
  --first "$OUT/fit-a.json" --repeat "$OUT/fit-b.json" \
  --out "$OUT/copy-support.json"
```

The generated tests need only the Python standard library. The diagnostic verifies the [ordering aggregate](../../../results/icml2027/screens/copy-calibration-ordering.json) at SHA-256 `2f6dd6b8087736c851d4647ec3a540a06b181c38c6be58301a55dacabb0b9f92` from the frozen integration `28c5bba`. It follows those commitments through the training and reference aggregates, original code and ordering protocol, fit pair, selector, reader and packet manifests. It rechecks the code and aggregate commitments before writing a case-free receipt. No document identifiers, individual proposals, score values, thresholds or model weights are exported.

The selected maxima describe a hypothetical single activation per eligible document. The separate all-activated summaries describe the frozen decision on these training inputs. The study uses clean prefixes and previously observed training packets. No neural probabilities, generated histories, changes in perplexity or generalization estimates are available. There is no retraining, parameter search, new threshold, development or sealed evaluation access. The receipt cannot nominate a model.
