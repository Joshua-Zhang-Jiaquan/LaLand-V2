# Where does added history change next-token loss?

The [registered width comparison](../width_trial/DESIGN.md) measures mean loss changes from adding lookup or neural history. The primary comparisons, their thresholds and simultaneous intervals stay unchanged. This supplemental breakdown uses no additional labels. It makes **no** selection decisions.

For the same 64 development histories, assign each of the last 256 targets to exactly one group, using the last previous occurrence of its ID strictly before the prediction.

| Group | Membership |
|---|---|
| Inside crop | Appears in the visible part of the last 4,096 positions of the sequence |
| Across boundary | Absent from the crop, but its last occurrence is at most 4,096 tokens away |
| Beyond 4,096 | Last previous occurrence is more than 4,096 tokens away |
| Unseen | No previous occurrence in the 16,384-position sequence |

The first prediction has 3,840 visible positions in the crop. The last has 4,095. The boundary group distinguishes an earlier occurrence from one farther than 4,096 positions away. A word can change groups as its repeated mentions enter the growing prefix. The outcome category is assigned only after scoring. Never expose it to the reader.

Here F1 and F2 mean the two separately trained models at 10B positions, step 11,778. A change to the second query at **fixed** F2 belongs to a [separate experiment](../refinement_trial/DESIGN.md). Preserve the seven control readers from [the original frozen comparison](../context_trial/DESIGN.md) at both widths and both models.

Show how the four groups contribute to the following shorter-minus-longer losses in the F1 and F2 comparison.

1. Neural history alone in the native model, including its trained pointer.
2. Both histories in the contextual reader.
3. Both histories in its fitted alternative.
4. Longer calibrated lookup at fixed short neural width.
5. Longer calibrated lookup at fixed full neural width.
6. Longer neural history at fixed full calibrated lookup.

Report the conditional mean on each group and the contribution to the all-target gain. The contributions sum to the all-target effect. Record improved and regressed greedy decisions when both predictions are available. The 4K neural, 16K calibrated index combination supplies loss only. Leave its accuracy blank. Report empty groups explicitly.

Also record changes by domain and counters for external state storage, available history and offline CPU work. Use the [online timing study](../calibrated_latency/README.md) for actual timed model requests. The full contextual reader searches earlier positions. A quality comparison does not show that a bounded lookup can match it. An older word need not be relevant to the prediction, and nearer occurrences can also have long dependencies. The breakdown cannot prove that any individual token was retrieved or required to predict the answer. Do not extrapolate from 16K to 262K or 524K.
