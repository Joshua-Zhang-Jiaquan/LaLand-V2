# Which earlier keys can we afford to keep?

[Paired reference](../crossed_history/README.md) · [Prior missing-key intervention](../crossed_history/MISSING.md) · [Archive encoding](../archive_pack/README.md)

## Starting point and scope

On 64 familiar histories, adding aligned keys to the 4K decoder with 16K word history saved 0.140615 nats (RL minus RA). Shifting those keys by half the archive gave back 0.127495 (RP minus RA). Distant repeats contributed 0.121839 to the first difference and 0.016072 to the second. These contrasts change both address and scoring inputs. The local reader also has no semantic support for some older words. Calling the whole effect better long-range reasoning would exceed this evidence.

This follow-up is designed **after** seeing [those results](../crossed_history/PRIMARY.md). Its aim is to test a smaller representation for earlier states and distinguish two inputs to the contextual reader. Freeze the design, path set, arithmetic and decision rules before scoring any new development output. No retraining, selection among heads, sealed confirmation or change to the bounded-address study. Retain all outcomes. The alternative reader has its own earlier results. Use the training-selected contextual head alone in this follow-up.

## Common source and support

Use the same original flat F2 step 11,778 at 10B training positions, seed 42. Score the last 256 IDs of each 16,384-token history in the same interleaved order on accepted prefixes. Keep the original two internal queries. Each new row shares the 4,096-token decoder trace and pointer, the 16,384-token word history, and the original lexical, candidate, residual, confidence and scoring rules. The short trace begins at offset 12,288. Access to long lexical history and the earlier keys is causal at the start of the scored suffix. Older keys come from an earlier neural pass and must be charged.

Each old event consists of its 640-channel pre-emission BF16 key and subsequently accepted ID. After acceptance, compute write surprise with the original F2 embedding, low-rank projection, shortlist and clipping to [0, 16]. The read-time surprise is always computed on the actual short neural state. All new paths retain support for every earlier event in the first address computation. They preserve word identity, chronology, lag features and the residual rule. In the later opportunity calculation, the local condition computes candidate exposure using recent keys only, leaving full lexical diversity intact. The global condition can also select earlier positions and inspect approximate candidate probabilities at those positions.

## Fixed interventions

Use the seven reference paths N4, C4_16, SX, RL, RA, RP and R16 from the [paired record](../crossed_history/result.json). Reproduce RA and RP from the retained inputs. Verify the control that uses local opportunities with exact old dot products and exact write surprises before taking the compressed measurements.

| New path | Earlier address dot products | Earlier write surprise | Opportunity |
|---|---|---|---|
| D | Exact | Exact | Local |
| V | Rotated | Exact | Local |
| W | Exact | Recomputed on rotated keys | Local |
| B | Rotated | Recomputed on rotated keys | Local |
| Q | Exact | Byte | Local |
| Zero | Constant zero | Byte | Local |
| Global | One mean key | Byte | Local |
| Time | Four chronological means per page | Byte | Local |
| Cluster | Four content groups per page | Byte | Local |
| Swap | Cluster assignments rotated within each page | Byte | Local |
| TimeAll | Same as Time | Byte | Global, using Time centers |
| ClusterAll | Same as Cluster | Byte | Global, using Cluster centers |
| SwapAll | Same as Swap | Byte | Global, using Swap centers |

For V and B rotate only the 12,288 old columns of the dot matrix by 6,144. For W and B rotate the earlier hidden vectors by 6,144 before computing the write surprise of the **actual** word at each position. These comparisons separate dot alignment from recomputing past confidence for mismatched words. The latter intervention can also change the marginal distribution of confidence. D and B use the same address inputs as RA and RP respectively. D versus RA and B versus RP vary access to earlier opportunities.

All byte codes quantize the original aligned write surprise by rounding 255 times the value divided by 16 to nearest, ties to even. Decode by multiplying by 16/255. Use FP64 intermediate arithmetic and FP32 decoded values. Zero uses one identically zero key. Global uses one mean of the whole closed archive. The other compressed paths process disjoint pages of 128 events. The primary **ClusterAll** uses the following deterministic partition.

1. At the end of each page, bisect the 128 keys into equal halves by their projection onto the farthest centered row. Assign ties by the original order, including the choice of the farthest row.
2. Recompute the direction as the high half mean minus the low half mean and reassign once. Apply the same two-step split to each resulting half. All sums use chronological positions and increasing coordinate order in FP64. Each of four groups has exactly 32 members.
3. Record the four mean keys rounded via FP32 to BF16, two selector bits and one byte of write surprise per event. Time uses four consecutive groups of 32 with the same storage. Swap shifts the Cluster selectors by 64 positions **within each page**. The centers, per-event write surprise, word IDs and group occupancies stay fixed.
4. Read with the same dot product divided by the channel count. Compute each similarity to a center once per query, then gather by selector. In the global opportunity path, use the selected center in place of the earlier neural key for the latent and shortlist scores. A center represents past events but cannot replace the actual accepted words. New queries and recent keys are unchanged.

Preserve all native and grouped probabilities before accepting each target. The 258-query product includes the two earlier rows needed for lag features. The independent 256-query opportunity product runs in 32-row blocks. The compressed reader receives only the packaged archive, recent keys, original word history and shared frozen parameters. Its score path has no dependency on raw old vectors. A separate offline oracle may expand retained centers to verify it.

## Tests and comparisons

Check all 64 unaltered measurements twice, from original captures. Check the local and full opportunity reference algebra against the earlier reader and compare the selected center scores to a direct expanded calculation on the first document. Test invariance through each changed cutoff at suffix offsets 0, 15, 16, 31, 32, 123 and 255 on that document. Verify probabilities at all changed cutoffs before observing the replacement, including the first one. Require unchanged support and discrete results, and absolute numerical errors no larger than 0.00002 in log probabilities. Reject any missing document or nonfinite result.

Report all losses, greedy hits, document wins, corrections, regressions and the same four retrospective history slices. Use the [existing paired procedure](../width_trial/DESIGN.md) for one simultaneous 95% family of 20 loss contrasts. Use 20,000 bootstrap samples of 16 documents per domain, sharing indices across paths, PCG64 seed 177313. Include pointwise and simultaneous intervals, with positive loss differences favoring the right reader.

| No. | Left minus right | Question |
|---:|---|---|
| 1 | D − RA | Add aligned earlier opportunities |
| 2 | B − RP | Add rotated earlier opportunities |
| 3 | V − D | Restore dot product alignment with intact write confidence |
| 4 | W − D | Restore write confidence with intact dot products |
| 5 | B − V | Restore write confidence with rotated dot products |
| 6 | B − W | Restore dot products with mismatched confidence |
| 7 | Q − D | Loss penalty of one byte for confidence |
| 8 | Zero − Global | Value of the global key offset |
| 9 | Global − Time | Value of chronological means |
| 10 | Time − Cluster | Content groups at local opportunity width |
| 11 | Swap − Cluster | Assignment alignment at local width |
| 12 | Time − TimeAll | Earlier opportunities with chronological means |
| 13 | Cluster − ClusterAll | Earlier opportunities with content groups |
| 14 | TimeAll − ClusterAll | Content groups at global opportunity width |
| 15 | SwapAll − ClusterAll | Assignment alignment at global width |
| 16 | RL − ClusterAll | Improvement over dropping older keys |
| 17 | ClusterAll − RA | Primary loss gap from compressing the aligned archive |
| 18 | ClusterAll − R16 | Gap to a full neural input |
| 19 | SX − ClusterAll | Improvement over the shared lexical gate |
| 20 | Q − Cluster | Effect of grouping earlier dot products alone |

Keep these five checks separate and disallow descriptive constants.

- **Retention** requires the upper bound on 17 below 0.02 nats per target. This tolerance would keep most of the known 0.140615 gain. It concerns the same development panel.
- **Improvement** requires a positive lower bound on 16 and a mean of at least 0.01.
- **Organization** requires positive lower bounds on both 14 and 15 and means of at least 0.002 on both.
- **Opportunity** requires a positive lower bound on 13 and a mean of at least 0.002.
- **Write precision** requires the upper bound on 7 below 0.002.

Use unrounded simultaneous bounds. If retention and improvement pass but organization fails, do not claim the learned utility of grouping by content. If another path appears better, report it descriptively without substituting it for the primary path.

## Work excluded from a speed claim

A grouped archive uses 506,880 bytes for 12,288 old keys versus 15,728,640 bytes at BF16. This omits the recent vectors, IDs, directory, write projection, page construction and scratch space. The 384 centers reduce dense vector products. The current implementation still expands scores over all old positions, visits earlier scalar features and ranks candidates. Record offline work separately. No constant-memory, sublinear retrieval, end-to-end latency, 262K accuracy or generation claim follows.
