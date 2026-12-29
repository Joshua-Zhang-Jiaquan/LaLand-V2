# Refit without the page-order feature

The [binary feature intervention](../layout_diagnosis/README.md) identified a sensitivity in the selector. We repeated the fit with that feature set to zero in every row. The other 15 overlap features and the intercept can adapt. The pointer and its access to actual page positions remain unchanged. We used exactly the same 4,046 both-only training wins, 5,581 first-only wins, ridge penalty 0.001 and frozen pair of branches. Only the initial training packet determines the new coefficients.

## Training packets

| Packet | Original exact | Refit exact | Original reads both | Refit reads both |
|---|---:|---:|---:|---:|
| Fit | 11,993 | 11,984 | 7,911 | 9,671 |
| Early | 12,468 | 12,460 | 7,827 | 9,666 |
| Late | 12,518 | 12,508 | 7,775 | 9,629 |
| Additional | 12,505 | 12,500 | 7,795 | 9,701 |

Each denominator is 16,384 queries. On the additional packet the five-answer deficit came from 2,393 updated values against 2,398. Counts for related answers (3,711), spans (6,396) and arithmetic (0) were unchanged. The refit relied more on the second page. Both sets of counts use the exact same protected lookup and the same input records. The [original](../chain_transfer/evidence/gated-training.json) and [refit](evidence/training.json) aggregates include first-query-only measurements. A separate implementation using start-aligned matches and double-precision pooled ID counts reproduced the additional packet.

## Synthetic transfer

| Condition | Original | Refit |
|---|---:|---:|
| Direct | 720 | 720 |
| Near rival | 640 | 640 |
| Revision | 720 | 720 |
| Stale first | 688 | 688 |
| Indirect | 360 | 720 |
| Missing evidence with weak rival, all slots abstain | 720 | 720 |
| Missing evidence with strong rival, all slots abstain | 0 | 0 |

Each [condition](evidence/synthetic.json) has 720 prompts from 16 families. The refit fixed the synthetic order dependency but left the missing-evidence failure intact. All 720 strong rivals without evidence received unsupported complete addresses. We examined these same synthetic families before the refit. This is a mechanistic follow-up. It supplies no independent validation or improvement in generated text. This experimental selector remains outside the registered models. The original frozen selector remains in the pending language and generation comparisons.

## Reproduction

Use the same verified training root and the original private selector described in [the training-only experiment](../chain_transfer/README.md). Keep both private parameter files off the repository. Each output destination must be new.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m order_ablation.train --training-root "$TRAIN" --reference "$SEL" --out "$REFIT"
python -m order_ablation.synthetic --reference "$SEL" --ablation "$REFIT/private-order-free.json" \
  --panel results/icml2027/screens/layout-panel.json --out "$SYNTHETIC"
cmp "$REFIT/aggregate.json" experiments/icml2027/order_ablation/evidence/training.json
cmp "$SYNTHETIC" experiments/icml2027/order_ablation/evidence/synthetic.json
python -m pytest -q experiments/icml2027/order_ablation/tests
```

Two runs reproduced identical parameter file and report bytes. The [tests](tests/test_order.py) check the reported controls and verify bit invariance when the order feature changes.
