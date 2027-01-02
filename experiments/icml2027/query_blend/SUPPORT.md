# Relay9 retrieval support under one query and the intact reader

Both paths score the same last 256 predictions on each of 64 16K histories (16,384 targets). Each prediction contributes a set of valid positions and a set of distinct retrieved word IDs. Reordering leaves a set unchanged. Distant positions are strictly more than 4,096 tokens back.

## Set overlap

Sizes are means per prediction. Each fraction divides the pooled intersection count by the indicated pooled size. An em dash means the denominator is zero.

| Set | Changed | Single | Intact | Common | Union | Retained from single | Common / intact | Common / union |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Positions | 4,869 (29.718%) | 36.823 | 36.823 | 36.514 | 37.132 | 99.162% | 99.161% | 98.337% |
| Words | 2,749 (16.779%) | 19.912 | 19.908 | 19.782 | 20.038 | 99.346% | 99.367% | 98.721% |
| Distant positions | 3,793 (23.151%) | 14.934 | 14.936 | 14.742 | 15.128 | 98.715% | 98.702% | 97.450% |
| Distant words | 2,174 (13.269%) | 8.876 | 8.874 | 8.783 | 8.967 | 98.955% | 98.971% | 97.948% |

## Observed next word in the retrieved set

| Retrieved support | Single | Intact |
|---|---:|---:|
| Any match | 12,038 (73.474%) | 12,040 (73.486%) |
| Any distant match | 8,648 (52.783%) | 8,650 (52.795%) |
| Distant matches only | 1,627 (9.930%) | 1,626 (9.924%) |

Both paths covered the target on 12,028 predictions. Neither covered it on 4,334. Moving from single to intact gained 12 and lost 10, a net change of +2 covered predictions (+0.0122 percentage points).

Only distant matches supported 7 gains and 8 losses. Those switches contributed -0.0061 points. Switches with a match within 4,096 positions contributed +0.0183 points. Both use the full target count. A change of distance with coverage on both sides contributes zero.

These descriptive counts use the observed word after retrieval. Presence in a retrieved set cannot establish that the model used the match or predicted the word.
