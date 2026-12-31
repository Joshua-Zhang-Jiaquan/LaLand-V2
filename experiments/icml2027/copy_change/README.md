# The value of copy calibration fell over training

The [early reader](../copy_state/TRANSFER.md) and [late reader](../stable_transfer/README.md) scored exactly the same 236 documents. At step 2,048 the recurrent head beat a static calibration by **0.004950** nats per target. At step 8,834 that advantage was **0.000994** using the same early coefficients, or **0.000597** after updating the calibration on the registered training data.

[Analysis fixed before the late aggregate](DESIGN.md) · [Paired estimates](change.json)

| Change in static-minus-recurrent NLL | 4K [95% interval] | 16K [95% interval] |
|---|---:|---:|
| Model changed, early coefficients fixed | −0.004504 [−0.005381, −0.003674] | −0.003955 [−0.004923, −0.003075] |
| Additional effect of updating the fit | −0.000104 [−0.000344, 0.000124] | −0.000398 [−0.000694, −0.000132] |
| Total change with separate training fits | −0.004608 [−0.005570, −0.003704] | −0.004353 [−0.005410, −0.003412] |

The second row compares relative gains. The static model's late score improved after refitting by 0.000186 [0.000085, 0.000287]. For the recurrent model the corresponding difference was −0.000212 [−0.000476, 0.000021]. These effects add up to the observed decrease in the recurrent model's relative advantage. A larger relative advantage for the older fit alone is insufficient reason to select that fit.

Ordinary 16K F2 loss fell by 1.247336 [1.200747, 1.294592] on these inputs. The decrease in correction gain is consistent with less room for calibration, although training progress, calibration drift and other changes to the model outputs are confounded. The later recurrence still has a small positive within-checkpoint effect. Nothing here demonstrates that the reader recovers more distant information.

## Replay

From `experiments/icml2027` use CPU-only single-thread settings. Only the two finished development archives and the checked-in training fits are needed. No model inference is performed. The program verifies each cumulative receipt, repeats numerical checks, and reconstructs the original intervals before pairing the checkpoint changes. It refuses changes to the document order or evidence binding.

```sh
python -B -m copy_change --first "$PRIVATE_EARLY" --second "$PRIVATE_LATE" \
  --report stable_transfer/evidence/development-8834.json \
  --expected e5c13881f8912cdd3decae3ad8d053f10cb80c5b3621b11f8e5963a4dfcef3ab \
  | cmp - copy_change/change.json
```
