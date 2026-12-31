# Does limiting the weight of old linear memory help at 65K?

**The primary test failed.** Under the fixed cue rule, limiting the influence of old background writes reduced loss by 0.000405 nats per target. Its paired 95% interval was [−0.000525, +0.001328]. Eleven of 20 pairs improved and nine worsened. The exact two-sided sign-flip sensitivity was 0.4372. The Chinese mean was +0.001052 and the English mean was −0.000243. Keep the training recipe unchanged.

[Protocol](DESIGN.md) · [All comparisons](f2-8954.json) · [Independent arithmetic check](../capped_check/README.md)

## What changed

At update 8,954, F2 reads two historical pages and the latest page exactly. The remaining writes enter its linear state. For the 65K targets, the intervention gave writes before position 49,152 one third the weight of recent ones, rescaling the corrected state to retain its count. The most recent segment boundaries were computed from the visible prefix. The same formula at 4K or 16K preserves the original state.

The planner still sees the full global summary. The first query, exact page selection and weights stay fixed. Changes to its linear readout can alter subsequent queries, the copy bias and the decoder. Even the recent-only variant can use older content through other paths. The experiment tests an inference intervention. Building the extra state has a cost which remains unmeasured on a GPU.

## What we measured

The same 40 packed English and Chinese development sequences supplied 10,240 suffix targets at each setting. Losses use a CPU BF16 forward pass. Paired intervals use 10,000 seed-42 draws over intact reciprocal pairs within language.

| Comparison in nats per target | Fixed cue | Native addresses |
|---|---:|---:|
| Base loss | 4.910894 | 4.939089 |
| Capped loss | 4.910489 | 4.938247 |
| Recent-only loss | 4.910848 | 4.937942 |
| Base minus capped | +0.000405 [−0.000525, +0.001328] | +0.000842 [+0.000098, +0.001571] |
| 16K minus capped 65K | −0.002438 [−0.007895, +0.000956] | −0.020159 [−0.030989, −0.010827] |
| 4K minus capped 65K | −0.000975 [−0.005525, +0.002169] | −0.028733 [−0.043835, −0.015047] |
| Donated minus intact with cap | +0.002722 [−0.000679, +0.007747] | −0.000326 [−0.009228, +0.008009] |
| Recent-only minus capped | +0.000358 [−0.000546, +0.001232] | −0.000305 [−0.001194, +0.000600] |
| Change in preceding contrast, intact minus donated | +0.000440 [−0.000904, +0.001769] | −0.000170 [−0.001403, +0.001078] |
| Base minus capped with pointer off | +0.000516 [−0.000486, +0.001510] | +0.000949 [+0.000134, +0.001737] |

The native reader improved slightly under the cap but still lost to its 16K counterpart. The primary, longer-context and old-write attribution criteria all failed. The donation replaces everything before the final 4K, including some recent background. The [buffered swap](../source_far/README.md) tests a different question with the last 16,640 tokens fixed. Every row here comes from reused development backgrounds. The table cannot establish quality on continuous long documents.

## Verification

The 480 forward interventions covered both selectors, three weights and both directions of the exchanges. Forty-eight independent checks exercised future-token changes and direct FP64 summation of the same feature map. Integer counts agreed. The largest relative discrepancy was below 2.7 × 10⁻⁷ in each of the mass and value coordinates. A separate reconstruction from the 20 private pair records matched all 68 contrasts, uncertainty intervals, direction counts, source controls, sign test and decisions.

From the experiment directory, supply the same authenticated [donor](../donor_65/README.md), [16K](../pointer_posterior/crop/README.md) and [65K](../pointer_posterior/long/README.md) private folders. `CAP` is an empty private folder for scoring or an authenticated copy for replay. Use the original reader snapshot through [historical_reader](../historical_reader/README.md). Record each progress receipt outside the scoring folder. To run the full forward pass, omit the receipt and replay flags and compare against the published report after all pairs complete.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
pin=5026bc9d3f8b683add36d05d400813493880bc55110b8be6087db4acb975d230
items=(--archive "$DONOR" --short "$CROP" --long "$LONG" --private "$CAP")
python -B -m historical_reader capped_memory.run --root "$ROUND" --pilot "$PILOT" \
    "${items[@]}" --replay --receipt "$pin" | cmp - capped_memory/f2-8954.json
python -B -m capped_check "${items[@]}" --receipt "$pin" --summary capped_memory/f2-8954.json
```
