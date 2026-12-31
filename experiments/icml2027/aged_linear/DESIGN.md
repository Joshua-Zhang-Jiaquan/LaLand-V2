# Use less old linear state without computing a second prediction

The [existing fixed-page comparison](../source_131/README.md) at step 11,394 found a positive loss penalty for exchanging distant history when direct copying was disabled. The full reader had no clear advantage over the shorter one. The alternative [two-pointer mixture](../scope_mix/README.md) could not establish an advantage over recent addresses. Test whether a single scalar change to the linear state can help when every exact page comes from the recent history.

## Intervention

Keep the trained F2, seed 42, both queries and the same 256 forced targets. Use the [registered reciprocal pairs](../source_131/DESIGN.md) only at steps 10,882 and 11,394. Both checkpoints precede exposure to these packets. Use 11,394 as primary, 10,882 as the earlier measurement. The source scores and both previous analyses are known. Do not use any later weights, new training run, held-out input or standalone 524K task.

Each full view covers 131,072 positions. It has a fixed boundary after the first 65,536, followed by 65,280 new prefix positions and eight scored blocks. At that boundary multiply **both** FP32 linear accumulators (inclusive and previous-page) by one half, including the denominator channel. Do this before receiving the next token. Do not change the local encoder, absolute positions, raw archive or lexical postings. Add all later writes at their original weight. At every scored block, use the two ordered pages from the 65K search verified against the original study and the latest page. All must be after the boundary. Subtract only their actual unit-weight contributions. No decayed page enters the exact set.

| Policy | Multiplier at the boundary | Count for the decoder |
|---|---:|---|
| Full | 1 | All nonexact positions |
| Half | 1/2 | All nonexact positions minus 32,768 |
| Reset | 0 | All nonexact positions minus 65,536 |
| Count control | 1/2 | All nonexact positions |

**Half** is the proposed treatment. The count is the sum of weights outside the exact bank. The refiner consults only the sign of the count, which stays positive. The last control holds that count at the full unweighted length for the decoder. Resetting the linear carry retains absolute positions and the local encoder boundary, unlike cropping the input. Also report the actual 65K crop and the global-address 131K predictor from the original study. No tuning of the multiplier, prefix length or addresses.

The intervention needs just two scalar tensor multiplications per boundary plus the count adjustment. Each prediction uses one writer history, one bank, two evidence queries, one causal decoder and one vocabulary projection per target. Evaluating multiple counterfactuals is diagnostic work. The implementation reuses the previous page search for the counterfactuals. It does not establish a moving-window algorithm or a measured throughput or storage saving.

## Causal and numerical checks

Repeat the exchange of the first 65,280 IDs, with the last 65,792 unchanged. All exchanged IDs are at least 65,537 positions from any scored target. Check the recent and global page digests and the full recent-address losses against the previous capture. Require exact invariance of reset predictions under this exchange. On the first reciprocal pair in each domain check that mutating a future label cannot change its own prediction, and that moving the planned scale to an explicit linear prefix calculation agrees to FP32 tolerance. Inspect all background counts and mass channels. Keep per-target outputs, labels and addresses private.

## Analysis

Score with and without the aligned pointer in the same pass. Primary outcome is ordinary pointer-enabled NLL in nats per target. A positive gain means the treatment has lower loss. Require strictly positive lower bounds for all of the following before describing a joint improvement on this panel.

1. Full minus Half with recent addresses.
2. Reset minus Half with recent addresses.
3. Exchanged Half minus intact Half.
4. Cropped 65K minus Half.
5. Global 131K minus Half.

Keep the count control, pointer-disabled scores, first and later slots, domain means, pair signs and changes between snapshots regardless of outcome. Use all 36 pairs equally, resampling whole pairs within three English and 33 math pairs, 10,000 shared draws at seed 42. Report paired percentile intervals with no correction across these exploratory comparisons. Neither the number of independent training seeds nor the range of domains supports selection or a benchmark claim.
