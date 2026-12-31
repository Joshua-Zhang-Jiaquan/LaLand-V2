# What changed after another 937 million positions at 65K?

[Follow-up through 10,882](evidence/step-10882.json) · [Results after all 2,048 updates](../stage_65/README.md)

F2 achieved the lowest ordinary language loss. Nearly all of its improvement was also present when the input was cropped to 4K. On this panel the additional benefit of the longer input remains uncertain.

[Analysis plan](DESIGN.md) · [Canonical gate receipts](anchors.json) · [Paired results](evidence/step-9728.json) · [Figure values](gain.csv)

![Paired 4K and 16K loss reductions, changes in gain and final gains for four readers](gain.svg)

## Matched trajectories

The four models completed 894 updates at 65,536 positions per sequence, covering **937,426,944 additional positions each**. The last common receipt before the [interruption](../restart_audit/README.md) was step 9,728. Positive progress is a decrease in loss. A gain is 4K loss minus 16K loss. Its change equals progress on 16K minus progress on 4K. Units are nats per target.

| Reader | 4K progress | 16K progress | Gain at 8,834 | Gain at 9,728 | Change in gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| F1 | 0.13457 | 0.13661 | −0.00153 | +0.00050 | +0.00204 [+0.00043, +0.00371] |
| F2 | 0.13241 | 0.13322 | −0.00018 | +0.00063 | +0.00081 [−0.00089, +0.00250] |
| H1 | 0.15391 | 0.16411 | −0.01692 | −0.00672 | +0.01020 [+0.00696, +0.01356] |
| H2 | 0.13717 | 0.14368 | −0.01053 | −0.00403 | +0.00651 [+0.00452, +0.00855] |

- **F2.** Both lengths improved. F2's 16K loss fell from 3.99263 to 3.85942. Relative to F1, the change in context gain was −0.00123 [−0.00302, +0.00065]. The data provide no clear evidence that the second read improved the use of older history.
- **H1 and H2.** The larger changes mainly reduced an existing disadvantage on longer inputs. Both final mean gains remain negative. The interval for each includes zero. This is insufficient evidence to select hierarchy.
- **Influence.** The change for F2 ranged from −0.00014 to +0.00148 when leaving out one domain. The largest absolute shift from dropping one document while retaining equal domain weights was 0.00023. The fitted slope over all eight time points was −0.00009 [−0.00166, +0.00151] per billion positions. A single endpoint and the full trajectory both leave considerable uncertainty.
- **Slots.** For F2 the change was +0.00453 [−0.00828, +0.01729] on the first token of each block and +0.00069 [−0.00090, +0.00230] over the next 31. Neither gives a clear gain.

## Scope

All comparisons use the **canonical 256-document development panel** with 64 English, Chinese, math and QA documents each. The published fresh 236-document score at step 8,834 uses a separate panel. All eight observations match source commitments, suffixes, byte counts and document order. The canonical report is bound to the step 8,834 gate through the corresponding development receipt. The final estimates use the same ordinary endpoints as the [paired window report](../window_gain/evidence/ordinary-9728.json). No discarded updates count.

Intervals resample whole documents within domain, paired across models, lengths and times. They condition on one seed. Mean effects at intermediate times were already known when the analysis was specified. There is no training-length control, no independent seed replication and no multiplicity adjustment. Additional data, learning rate and training length change together. Every scored input here is at most 16K. The [continuous 65K](../source_65/DESIGN.md) and [buffered 131K](../source_131/DESIGN.md) interventions ask different questions.

## Replay

From `experiments/icml2027`, use one CPU thread and the read-only round-four store. The replay matched twice, including the earlier gate receipts. Only aggregate values are published. The data export uses standard-library Python. Rendering the figure requires Matplotlib 3.9.2 and DejaVu Sans.

```sh
python -B -m retained_context.run --root "$ROUND_FOUR" --through 9728 \
  --pin c2c80f830f92cc783a1b83ce7d65d1d259d463e1113617298da38dc7d17d019d \
  | cmp - retained_context/evidence/step-9728.json
python -BS retained_context/render.py | cmp - retained_context/gain.csv
python -B retained_context/render.py --format svg | cmp - retained_context/gain.svg
```
