# Does the numerically matched decoder retain the CPU saving?

The [attention trace](../attention_numerics/DESIGN.md) showed agreement on 128 forced decisions when we retained the original 32 query rows and 80 key columns inside attention. The [earlier weight comparison](../prepared_time/README.md) used smaller attention shapes for its incremental path. That path changed one greedy decision with no lexical matches. Recheck both timings and numerical agreement after fixing both axes.

Use the same seed-42 F2 weights at step 11,394, prefix length 130,816, two queries, full lexical horizon, one CPU thread, inference mode, BF16 and batch one. Preserve the [weight comparison](../prepared_time/DESIGN.md) in full, changing only the incremental path in B and D. Retain the original precision policy for each letter. Every linear projection and feed-forward operation in the incremental body uses the active row. Only the attention block restores the native dimensions, with masked zero padding. The increment still caches K/V and uses all observed tokens in each clean commit.

| Treatment | Weight handling | Decoder |
|---|---|---|
| A | Native autocast cache | Historical 32 positions |
| B | Native autocast cache | Incremental projections, original attention shape |
| C | Fresh mixed-precision replica | Historical 32 positions |
| D | Fresh mixed-precision replica | Incremental projections, original attention shape |

The main question is C/D, the ratio of total CPU time within order, median over four measured orders. Also give A/B, A/C, B/D and A/D, with elapsed and process clocks and the full registered breakdown. The trials use the generated repeat request, one excluded warmup per path and all four counterbalanced orders. They include preparation and synchronous release. Report all durations in a complete run, including any regressions. No comparison relies on clocks from previous processes.

Require identical full emission, pointer, posting, decision and sequence digests across all four treatments in separate untimed runs on the repeated and clean forced requests. Confirm that all forced records match the original non-incremental decoder in the pinned comparison. The measured runs must reproduce the same step signatures and both clean commits. In an additional check with no forced continuation, let A and D generate 64 greedy tokens each from both of the same prefixes. Require exact agreement on all decisions and resulting token IDs. This check uses no future token to compute or select the next prediction. A failed comparison excludes a claim of parity. Two artificial prefixes do not establish general numerical equivalence.

No changes to the trained model, training jobs, held-out access or official decoder. The result cannot certify GPU performance or language quality.
