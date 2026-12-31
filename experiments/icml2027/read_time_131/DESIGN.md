# CPU implementation check at 131K

This comparison extends the [65K timing method](../reader_cost/DESIGN.md) to the settings in the [one-query transfer diagnostic](../read_cost_131/DESIGN.md). The earlier 65K-trained model had lower loss on this panel with the shorter neural prefix. The step 11,394 source comparison remains unread. This timing protocol uses **only generated IDs**, with the same seed and timing order as the prior measurement. It cannot measure accuracy, a production speedup or a selection criterion.

Use F2 at the verified end of 131K training, cycle four, seed 42, step 11,394. Run on CPU, batch one, one thread, BF16 autocast without the parameter cache. The generated prompt has 130,816 IDs. The last 16 match an early phrase. Score the same 64 forced successors across the two ensuing blocks in every condition. Real greedy decisions must be computed before the accepted IDs enter the predictor. No lexical odds reset occurs within the request.

| Path | Neural prefix | Queries | Lexical prefix |
|---|---:|---:|---:|
| A | 65,280 | 1 | 130,816 |
| B | 65,280 | 2 | 130,816 |
| C | 130,816 | 1 | 130,816 |
| D | 130,816 | 2 | 130,816 |

One warmup per path in ABCD order, then four passes ABDC, BCAD, CDBA and DACB. Include all four measured requests per path. Verify counts using actual query projections, identical candidate decisions and losses for each repeated path, lexical activity on every target, and correspondence between the absolute index and local neural cursor. Preflight the synthetic prefix against a simple scan. Use no concurrent invocation of the same model. Reject an incomplete timing run.

Measure process CPU time and elapsed time from fresh session construction through prefill, first prediction and remaining 63 predictions. Report paired median, minimum and maximum ratios of D to A, C to A, D to B, B to A, D to C. Include the first prediction with and without prefill and all 64 with prefill. The primary timing is the paired median D/A total CPU time. Keep the other clock and each ratio visible. The model uses slow reference autoregressive inference on this shared host. Scheduling, caching, thermal state and other work can affect the two clocks. No GPU measurement or confidence interval is inferred.
