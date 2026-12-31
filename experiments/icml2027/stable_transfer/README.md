# The recurrent copy adjustment still helps at step 8,834

At step 8,834 the 16K reader with a recurrent estimate of copying reliability scored **4.008212 nats per target**, versus 4.008809 for a static calibration and 4.010041 for unmodified F2. The recurrence starts from zero at each 32-token block. It sees the realized previous tokens under teacher forcing. Its contribution is small and local.

[Design](DESIGN.md) · [Independent training check](../stable_copy/README.md) · [Entry decision](ENTRY.md) · [Complete development aggregate](evidence/development-8834.json) · [Paired change over training](../copy_change/README.md)

## Paired development results

All 236 development documents contributed 256 targets per context length. Estimates give equal weight to each of the four domains, with 59 documents per domain. Intervals come from 10,000 paired document resamples, stratified by domain at seed 42. The 4K and 16K columns give control loss minus recurrent loss. Positive values favor the recurrent adjustment.

| Control | 4K gain [95% interval] | 16K gain [95% interval] |
|---|---:|---:|
| Original F2 | +0.001269 [0.000757, 0.001800] | +0.001829 [0.001239, 0.002470] |
| Intercept only | +0.000595 [0.000181, 0.001001] | +0.001082 [0.000612, 0.001574] |
| Static calibration | +0.000415 [0.000205, 0.000667] | +0.000597 [0.000338, 0.000912] |
| Recurrent state clamped to zero | +0.000591 [0.000339, 0.000892] | +0.000725 [0.000430, 0.001086] |
| Last residual | +0.000321 [0.000131, 0.000546] | +0.000466 [0.000234, 0.000755] |
| Past gate | +0.000504 [0.000273, 0.000753] | +0.000659 [0.000395, 0.000961] |
| Slot position | +0.000437 [0.000221, 0.000692] | +0.000615 [0.000353, 0.000930] |

All three registered local criteria passed. Clamping the state changed no first-slot predictions, as required. Over the other 31 positions the average 16K gain from the state was 0.000748 nats. Even when the fit is held fixed, the state therefore has a small measurable effect after the first token.

The gain over static calibration grew by 0.000182 [0.000023, 0.000379] between 4K and 16K. However, recurrent 4K loss minus recurrent 16K loss was **−0.005258 [−0.013210, 0.003515]**. The longer window still lacks evidence of an absolute benefit. These paired differences condition on a single trained model and a reused panel. No generation or deployment costs were measured.

## Numerical reliability

The [earlier failure](../copy_late/README.md) remains a separate result. The qualified two-level FP32 normalization was compared with a normalized FP64 target likelihood on 120,832 positions across the two lengths. Maximum discrepancies were 0.000001998 for the direct formula and 0.000002941 for the independently assembled distribution, within the registered 0.00002 bound. The old arithmetic exceeded 0.0002 on 24 evaluations across 10 document-length observations, with a maximum of 0.000324.

The eight literal checks passed at both mutation offsets. Maximum discrepancy for the literal comparisons was below 4 × 10⁻¹⁵. Original CPU-to-GPU mean absolute document differences were 0.001254 at 4K and 0.001424 at 16K. These platform discrepancies exceed the local gain. All treatment contrasts are paired on CPU outputs. Direct hardware evidence would be necessary before adopting the change.

The separate [entry instructions](ENTRY.md) reproduce the run. The aggregate was recovered byte for byte from the completed private archive. No token sequences, fitted development labels, per-document predictions or private files are attached.
