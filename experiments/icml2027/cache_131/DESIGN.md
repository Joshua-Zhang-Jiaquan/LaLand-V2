# Does an exact continuation index benefit from evidence beyond 65,536 tokens?

December 31, 2026. We registered this analysis after the [neural prefix exchange](../source_131/README.md) and [shared decoder control](../scope_mix/README.md) at step 10,882. The cache scores on these records and all step 11,394 results were still unknown. This is a mechanism diagnostic on the training stream. It cannot change the current recipe or promotion decision. Use no sealed data.

## Population and weights

Use both registered F2 checkpoints at seed 42, step 10,882 as baseline and 11,394 as the primary endpoint. Require each [source archive](../source_131/DESIGN.md), independent commitment, successful gates, all input hashes and complete prior numerical checks before use. Do not reuse a later checkpoint. Both scheduled checkpoints precede these packets.

Keep the same 72 continuous training histories and all 18,432 labels. Use the original 36 reciprocal pairs in their recorded order, three English followed by 33 math. These are previously inspected and highly imbalanced. Keep native 65,536 neural NLLs fixed in the primary contrast. Repeat using intact 131,072 neural NLLs. No neural input or hidden state changes across cache conditions.

## Intervention

Reuse the [exact cache](../suffix_cache/engine.py) without tuning. Query before appending each observed ID. Use the last four visible IDs, at most four recent occurrences, exact extensions through 16 IDs and equal votes over the longest ties. The three policies are fixed Q (equal neural and empirical probability when active), the static equal mixture of neural and Q, and the sequential posterior mixture with the same initial mass. Reset at the first of 256 scored targets.

| Cache | Observed input including the scored suffix |
|---|---|
| Nominal | Last 65,536 tokens |
| Buffered | Last 65,792 tokens |
| Full | All 131,072 tokens |
| Exchanged | Partner's first 65,280 tokens followed by the recipient's last 65,792 |

The last position changed by exchange is 65,279. The first target is 130,816. The minimum distance is **65,537**. The primary length contrast uses the buffered control so that extending the index adds only evidence beyond the threshold. The nominal contrast is secondary. The exchange changes only cache history. Audit every posting against an independent scan, every label mixture against separate log-space arithmetic and the cumulative posterior identity. Verify invariance to future mutation on generated data and reconcile the same query activity and targets across the two checkpoints.

## Effects and decision rule

Use nats per target. The primary statistic is buffered posterior NLL minus full posterior NLL at step 11,394, with the native 65,536 neural reader. Require strictly positive 95% lower limits for this contrast, neural base minus full posterior, and exchanged minus intact full posterior before describing evidence of useful lexical access at this distance on this panel. Hold the comparison if a required observation is missing.

Report the same three contrasts and the nominal comparison for every policy. Also report the effect of increasing neural input length by comparing the two neural input lengths with the same cache policy at each checkpoint, and the paired change across checkpoints. Neural width comparisons share weights within each checkpoint. Differences between checkpoints also include added exposure and the learning rate schedule.

To credit adaptation over fixed Q also require positive lower limits for full fixed minus posterior, full static minus posterior, and the posterior length gain minus the fixed length gain. Expose the portion of posterior length gain contributed by positions where a chosen full-cache winner before 65,280 supplied the true ID. These outcome labels never participate in prediction. Retain contributions on all remaining positions.

Resample whole reciprocal pairs within domain, with 10,000 shared percentile draws at PCG64 seed 42. Each pair has equal weight. Report domain means, signs and range of leave-one-pair-out means. No independence over seeds, natural-language coverage, GPU timing, learned retrieval advantage or reasoning claim follows. Even a favorable effect could be driven entirely by repeated strings.
