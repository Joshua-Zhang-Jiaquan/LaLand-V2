# Can longer training reduce the penalty for using a longer history?

Use only predictions from the existing four-reader development gates at the same 131,072 positions. We have seen the gates through 65K training and the first 131K results. The 262K endpoints are pending. This is an exploratory analysis on reused development data. It cannot advance a run, change the training recipe, enter the selection rule or unlock confirmation.

A comparison between training widths also changes the inputs to the primary retrieval and language tests. To hold the evaluation inputs fixed, combine the **additional 131K probe** after 65K training, the primary 131K report after 131K training and the **additional 131K probe** after 262K training. Evaluate only a complete common stage across F1, F2, H1 and H2. Verify every primary and extra decision against independent public checkpoint and decision digests. Require exactly matched 40 constructed histories with 256 common targets each, ordered 20 per language. Check the separate 40 injection cases, their distances and inputs independently. Use no new inference, no other development inputs and no test data.

| Step | Width just trained | Matched scoring width | Same-checkpoint additional comparison |
| ---: | ---: | ---: | --- |
| 10,882 | 65,536 | 131,072 | 65K versus 131K |
| 11,394 | 131,072 | 131,072 | None |
| 11,650 | 262,144 | 131,072 | 131K versus 262K |

Let G be the mean NLL at 4K minus the NLL at 131K, in nats per target. Higher G favors using the longer context. The primary question is whether F2 now benefits absolutely from 131K and whether that benefit increased from its own pre-131K value. A narrowing penalty is possible even if absolute G stays negative. Report four comparisons at 11,650.

1. F2 G at 11,650.
2. F2 G at 11,650 minus F2 G at 10,882.
3. F2 G minus F1 G at 11,650.
4. Change in F2 G minus change in F1 G over the same interval.

For the interim report replace 11,650 with 11,394. Repeat for H2 and H1 separately as secondary evidence. Give paired pointwise percentile intervals from 10,000 whole-history resamples within language, PCG64 seed 42. Also report a simultaneous 95% band for the four contrasts in each family at each reading. Use the 95th percentile of the largest absolute bootstrap error across the four in nats. This adjustment covers neither other metrics nor repeated readings. Do not call an absolute gain if the first lower band is nonpositive, or a trained advantage for the second query if either the third or the fourth lower band is nonpositive.

Show G for first positions in each 32-token block and for the other 31 positions. Derive the latter from the stored first-position and full NLLs. Give every reader's change in loss at each scoring length. On the separate injected task, count latest versus stale edits, transitions in correctness and exact outcomes with the evidence present or removed. Do not pool the two tasks. Report closer adjacent lengths only at the checkpoints where both are actually available. For those comparisons verify input suffixes, scorer bytes, 4K scores and training checkpoint identity. No cross-checkpoint substitution.

Training exposure, content, learning rate and width all change together. All estimates refer to one seed. This exercise cannot establish a causal effect of changing the curriculum, effective context beyond 262K, the value of a particular page or a gain on unaltered natural text.
