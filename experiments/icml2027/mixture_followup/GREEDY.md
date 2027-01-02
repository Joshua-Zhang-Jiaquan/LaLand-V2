# Which predictions changed on the remaining 172 histories?

[Fixed-weight loss results](README.md) · [Earlier 64](../mixture_transfer/GREEDY.md) · [Protocol](../mixture_transfer/MIXTURE_CHECK.md) · [Released aggregate](mix-dense-rest.json)

The Credit blend got **21,189 of 44,032 right (48.122%)**. It corrected 458 contextual mistakes and introduced 253, a gain of 205 next tokens. Accuracy rose on 103 histories, fell on 37 and tied on 32. Removing the strongest win left a 0.450 percentage point gain.

For each full-vocabulary prediction we use the accepted prefix and the same F2 step 11,778 outputs. Each blend assigns 75% probability weight to the contextual reader and 25% to a transferred step 4,096 head before choosing a single token. Each row compares Credit after two external reads with the named reference, except for the last three within-head comparisons. Positive differences favor the first reader.

| Comparison | Reference hits | Corrected | Lost | Gain in points | Pointwise 95% | Adjusted p | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| Native | 15,565 | 6,901 | 1,277 | +12.7725 | [+11.0169, +14.6826] | 0.000360 | Yes |
| Edit | 20,144 | 2,048 | 1,003 | +2.3733 | [+2.0621, +2.6935] | 0.000360 | Yes |
| Complete lexical | 20,079 | 2,068 | 958 | +2.5209 | [+2.1643, +2.8888] | 0.000360 | Yes |
| Neural cache | 18,653 | 3,598 | 1,062 | +5.7594 | [+4.9146, +6.6770] | 0.000360 | Yes |
| Shared | 20,229 | 1,888 | 928 | +2.1802 | [+1.8668, +2.5005] | 0.000360 | Yes |
| Alternative contextual | 21,009 | 708 | 528 | +0.4088 | [+0.2385, +0.5837] | 0.000480 | Yes |
| Contextual | 20,984 | 458 | 253 | +0.4656 | [+0.3429, +0.5905] | 0.000360 | Yes |
| Credit alone | 21,107 | 1,071 | 989 | +0.1862 | [-0.0182, +0.3997] | 0.892191 | No |
| Plain blend ×1 | 21,140 | 212 | 163 | +0.1113 | [+0.0363, +0.1885] | 0.138999 | No |
| Plain blend ×2 | 21,172 | 192 | 175 | +0.0386 | [-0.0386, +0.1158] | 1.000000 | No |
| Confidence blend ×1 | 21,152 | 167 | 130 | +0.0840 | [+0.0159, +0.1522] | 0.317517 | No |
| Confidence blend ×2 | 21,173 | 118 | 102 | +0.0363 | [-0.0273, +0.0999] | 1.000000 | No |
| Follow blend ×1 | 21,144 | 176 | 131 | +0.1022 | [+0.0273, +0.1794] | 0.183358 | No |
| Follow blend ×2 | 21,188 | 82 | 81 | +0.0023 | [-0.0500, +0.0568] | 1.000000 | No |
| Credit blend ×1 | 21,141 | 166 | 118 | +0.1090 | [+0.0409, +0.1794] | 0.053239 | No |
| Plain second vs first | 21,140 | 135 | 103 | +0.0727 | [+0.0091, +0.1340] | 0.336597 | No |
| Confidence second vs first | 21,152 | 115 | 94 | +0.0477 | [-0.0045, +0.0977] | 0.892191 | No |
| Follow second vs first | 21,144 | 153 | 109 | +0.0999 | [+0.0273, +0.1726] | 0.163438 | No |

## What we can conclude

Credit and Follow differed by **one hit**. Credit corrected 82 of Follow’s mistakes and gave up 81 correct choices. The difference is unresolved. Credit’s second read added 48 hits. Its adjusted p of 0.05324 misses the 0.05 criterion. Its loss gain was 0.004809 nats, below the 0.01 threshold.

Overall, 7 of 18 accuracy comparisons passed. The selected blend reduced contextual loss from 2.832652 to 2.819505 nats. These ordinary development histories were used in earlier studies. Report them separately from the first 64. The results do not isolate the training mechanism or measure generated answers.

## Checks and scope

The [verifier](greedy.py) reuses the [first comparison’s arithmetic](../mixture_transfer/greedy.py) with this group’s IDs, denominators and fixed-reference digests. It reconciles hit counts, overlapping corrections, document signs, domain totals and the omission of each strongest win. It reapplies Holm correction to 18 contrasts per metric and accounts for both planned groups. The intervals resample documents within domains and are pointwise. Across all 16 predictions the largest mean loss discrepancy against [the fixed calculation](mix-fixed-rest.json) was 1.264078e-10 nats. The reported maximum individual discrepancy was 9.100012e-07 nats. The release supplies aggregates. Recomputing predictions, raw sign tests and resamples requires private data.

Source SHA-256 `43ce02b36d29df78ca12590961b9a313675e5e66cf86c8d2251631bbe9d3566d`.

Run from `experiments/icml2027`.

~~~bash
python -B -m mixture_followup.greedy | cmp - mixture_followup/GREEDY.md
python -B -m unittest discover -s mixture_followup/tests -p test_dense.py
~~~
