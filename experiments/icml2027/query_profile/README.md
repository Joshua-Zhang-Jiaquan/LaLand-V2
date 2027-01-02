# F2 retains its measured language quality with one neural query

[Fixed-weight design](../refinement_trial/DESIGN.md) · [Primary results](../refinement_trial/TABLES.md) · [Supplement design](DESIGN.md) · [Domain, distance and hit tables](TABLES.md) · [Serial timing design](../query_latency/DESIGN.md)

**Use single-query F2 as the first cost candidate.** Adding the second internal query at 16K changed contextual loss from **2.640210 to 2.640240**. The paired reduction was −0.000030 nats, with a simultaneous 95% interval of **[−0.000638, +0.000579]**. The upper limit is well below the registered benefit of 0.01 nats. The second query improved loss on 34 of the 64 documents, corrected 21 greedy predictions and lost 27. Retain the intact checkpoint as a control. These are development results on familiar histories at one seed.

![One versus two neural queries and equal-query checkpoint comparison](queries.svg)

## What this isolates

The same flat F2 weights, learned first query, pointer and external contextual reader score the last 256 accepted tokens in each document. The intervention suppresses the feedback difference on the entire neural input, then recaptures the vocabulary probabilities and the representations used by the reader. No weights are refitted. The two external distributions in the [Credit mixture](../mixture_transfer/README.md) have not been tested together under this intervention.

| Neural input and prediction | Single F2 | Intact F2 | Gain from second query | Simultaneous 95% |
|---|---:|---:|---:|---:|
| 4K contextual | 2.793474 | 2.793136 | +0.000338 | [−0.000365, +0.001042] |
| 16K native | 3.479872 | 3.479843 | +0.000029 | [−0.000433, +0.000490] |
| 16K calibrated | 3.040955 | 3.040960 | −0.000005 | [−0.000387, +0.000378] |
| 16K contextual | 2.640210 | 2.640240 | −0.000030 | [−0.000638, +0.000579] |
| 16K separate confidence | 2.642755 | 2.642820 | −0.000065 | [−0.000678, +0.000549] |

At 16K, subtracting the native effect from the contextual effect gives −0.000058 nats [−0.000653, +0.000537]. The proposed interaction is unresolved. All twelve primary intervals include zero. The 946 targets last seen more than 4,096 positions back contributed +0.000064 nats per overall target. They produced zero corrections and one regression. A small positive contribution within this descriptive slice is insufficient evidence of more accurate long-range retrieval.

## Separate checkpoints at one query

At 16K with the contextual reader, the trained F1 baseline scored 2.646721 nats and 8,229 hits. F2 with its first query scored 2.640210 and 8,258. The exploratory equal-query reduction of **0.006511** has simultaneous interval **[−0.006493, +0.019516]**. A similar comparison at 4K gave +0.004001 [−0.010721, +0.018723]. The extra query's effect changed by −0.000368 [−0.001346, +0.000610] from 4K to 16K. All twelve supplemental intervals include zero.

The observed F1 to F2 gap is already present when serving both with one query. These two training histories cannot tell us whether training with a second query helped, or which checkpoint would lead at other seeds. The larger [ordinary replay](../single_backoff/TABLES.md) uses a different sample and prediction policy. Its contrasts should be reported separately.

## Verification and scope

- Seed 42, step 11,778, 10B training positions. The 64 shifted development histories rotate across English, Chinese, math and QA. Every view uses the same 16,384 targets. No confirmation split or new training was used.
- At both widths an intact wrapper matched the corresponding original capture bit for bit on the first document. A second implementation using the native switch matched the one-query path. The trace includes the prefix mutation. At 4K the query projection ran 6 times versus 12. At 16K it ran 18 times versus 36. These are offline trace counts.
- Replayed all 128 one-query score records. The main and supplemental reducers reproduced their JSON files byte for byte. A separate implementation using document multiplicities reconstructed the reported means, standard errors, pointwise intervals and simultaneous limits to better than 3 × 10⁻¹³ nats. It used the same paired bootstrap draws. Two families of twelve each use 20,000 resamples within domains. Their limits cover the respective family only.
- The [main aggregate](../refinement_trial/result.json) and [supplement](result.json) contain study and input hashes. Checks here reconnect the original [history evidence](../history_profile/profile.json), domain sums, hit changes, intervention, interval arithmetic and published reports. Recomputing sample statistics from scratch requires the private development records.

From `experiments/icml2027` with the paths in the [protocol](../refinement_trial/README.md), run the following offline checks.

```bash
python -B -m query_profile.report --check
out="$(mktemp -d)"
python -B -m query_profile.figure > "$out/queries.svg"
cmp "$out/queries.svg" query_profile/queries.svg
python -B -m query_profile.figure --html > "$out/queries.html"
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider query_profile/tests refinement_trial/tests
```

The [timing experiment](../query_latency/DESIGN.md) measures requests separately. Query count alone does not determine end-to-end throughput. An external reader still has to build its own candidate set and probabilities.
