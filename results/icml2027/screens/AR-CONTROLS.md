# Autoregressive models at equal exposure

[Paired analysis](../../../experiments/icml2027/control_panel/README.md) · [All results](../LATEST.md) · [Architecture factors](FACTORIAL.md)

**S30 and S34 had similar text loss. Their answer recovery differed sharply.** We compared two flat lexical readers with the dense causal model at seed 42. Each model trained for 512 updates and 268,435,456 positions. These comparisons were chosen after seeing S34. They hold the autoregressive decoder family fixed. Training costs and other architectural choices differ.

## Dense control

| Model | 16K NLL | 4K minus 16K | Exact linked | Net English / Chinese | Positions/s | Billed H100-hours |
|---|---:|---:|---:|---:|---:|---:|
| [S29 lexical](s29-flat-ar-s42.json) | 6.6824 | −0.0253 | 221/512 | 0 / 7 | 361,071 | 2.302 |
| [S30 lexical, two tied updates](s30-flat-ar-loop-s42.json) | 6.6271 | −0.0354 | 219/512 | 0 / 6 | 357,389 | 2.304 |
| [S34 dense](s34-dense-s42.json) | 6.6297 | −0.0466 | 0/512 | 0 / 0 | 424,391 | 1.773 |

Negative 4K minus 16K values mean the extra prefix raised loss on the same suffix. Both lexical readers had zero net English single-key recoveries in 20 trials. S30 had 15.8% lower synchronized throughput than dense S34 and consumed 0.531 more H100-hours.

| Paired difference | S29 minus S34 | S30 minus S34 |
|---|---:|---:|
| 16K text loss in nats/token | +0.0527 [−0.0484, +0.1455] | −0.0026 [−0.0987, +0.0852] |
| 4K minus 16K loss | +0.0213 [+0.0076, +0.0358] | +0.0112 [−0.0043, +0.0276] |
| Linked causal loss in nats/token | −3.5901 [−3.8629, −3.3065] | −3.6013 [−3.8606, −3.3263] |
| Linked exact in percentage points | +43.16 [+41.21, +45.12] | +42.77 [+40.62, +44.92] |
| Net single-key recovery in percentage points | +17.5 [+7.5, +27.5] | +15.0 [+5.0, +25.0] |

The [paired records](ar-control-34.json) use 10,000 stratified document draws and pointwise 95% intervals. Both 16K text intervals include zero. The S30 point estimate is a 0.039% reduction. This is below the planned 0.5% confirmation threshold, which requires matched cost and fresh seeds. S29 already achieves comparable retrieval without the tied updates. The comparison against S34 cannot attribute the retrieval gains to state iteration.

Two reconstructions agreed byte for byte. SHA-256 of the published record is `a3ce4e4d7e798a77a97d2fa7836caa922fe0c064bf2c4903a182fcfed81b2c0d`. Use the linked public verifier for the point estimates and identity checks. Reproducing draws requires private development records.

## Sliding-window control

[S35](s35-window-s42.json) reached **6.0480** on ordinary 16K text. It used 199.68M parameters and a local 1,024-position causal window. The same 256 suffixes scored almost identically at 4K and 16K, with a difference of +0.000014 nats/token. The model generated zero of 512 linked answers exactly and had zero net single-key recoveries. Low suffix loss alone cannot establish effective long-range memory.

| Paired difference | S35 minus S34 | S30 minus S35 | S29 minus S35 |
|---|---:|---:|---:|
| 16K text loss in nats/token | −0.5817 [−0.6250, −0.5422] | +0.5791 [+0.5007, +0.6472] | +0.6344 [+0.5523, +0.7068] |
| 4K minus 16K loss | +0.0466 [+0.0346, +0.0597] | −0.0354 [−0.0469, −0.0237] | −0.0253 [−0.0364, −0.0145] |
| Linked causal loss in nats/token | −0.1587 [−0.1950, −0.1212] | −3.4427 [−3.7075, −3.1626] | −3.4314 [−3.7042, −3.1420] |
| Linked exact in percentage points | 0 [0, 0] | +42.77 [+40.62, +44.92] | +43.16 [+41.21, +45.12] |
| Net single-key recovery in percentage points | 0 [0, 0] | +15.0 [+5.0, +25.0] | +17.5 [+7.5, +27.5] |

The [paired S35 record](ar-control-35.json) uses the same document bootstrap. SHA-256 `e46496b3ec2f9269e716530f598e28c5e1160a133998cbda9fd23b95cfc59223`. S35 used 5.056 billed H100-hours, 3.282 more than S34. Matched training cost remains a separate decision.

### Why check the implementation?

| Eight-rank measurement | S34 dense | S35 sliding window |
|---|---:|---:|
| Synchronized positions/s, updates 21–120 | 424,391 | 129,725 |
| Logical matrix work at update 2, PFLOP | 1.9064 | 0.8471 |
| Fused cuDNN attention calls in forward | 224 | 14,336 |
| Fused calls in backward | 224 | 14,336 |
| Fused calls during gradient-enabled recomputation | 128 | 11,264 |
| All fused attention calls | 576 | 39,936 |
| All recorded operator calls | 99,928 | 1,778,696 |
| Floating-point outputs outside the arithmetic model | 0 | 3,992,748,032 |

S35 used 44.4% of the counted matrix work and achieved 30.6% of the measured throughput. The window implementation groups two 128-query tiles per call. Each tile handles a rectangle of 1,151 keys and masks out invalid pairs. It also keeps fewer layers between forward and backward. This produced 69.3 times as many fused attention calls. The operator count suggests testing larger tile groups under a memory cap. It does not isolate the cost of dispatch, masking, recomputation or memory movement. An operator call is distinct from a CUDA kernel launch.

Both [operator traces](attention-34-35.json) were checked against their screen receipts. The [standalone reproduction](../../../experiments/icml2027/attention_account/README.md) verifies geometry, rank totals and aggregate ratios. Two builds returned SHA-256 `9c523649166828a46a8c05118c688ce27ca52a69da42609e10b38b78433998bc`. Keep the original implementation fixed for any continuation.

### Where S35 can use history

The [source audit](../../../experiments/icml2027/window_review/README.md) found no future-token path in the tested attention masks or cached appends. Each of 28 layers can move information 1,023 positions. The next-token shift gives a maximum reach of **28,645 preceding IDs**. This covers the full 16K input in principle. It cannot explain the lack of retrieval within that span.

For the [registered development placements](window-reach.json), structural ceilings on the net intact-minus-removed answer count are 20, 8, 4, 2 and 0 per language at 16K, 65K, 131K, 262K and 524K. A gap above 28,636 puts every changed ID beyond reach. At 524K, intact and removed prompts must have the same answer under deterministic evaluation. S35 cannot reach the required two net recoveries per language there. This calculation uses placement arithmetic and architecture source. No long-context experiment ran.

A separate [tile grouping prototype](../../../experiments/icml2027/window_groups/README.md) preserves the sliding window and changes how queries are packed. Its group-eight configuration predicts 9,984 fused attention calls per update at this geometry. The geometry, forward, gradient and cache checks passed on CPU. Peak H100 memory and speed remain unmeasured. Original S35 training and any registered continuation keep the frozen implementation.

## Linear attention control

[S36](s36-linear-s42.json) reached 6.7754 nats per token on 16K text and 6.8481 on linked answers. It recovered 0 of 512 linked answers and had zero net single-key recoveries in each language. The linear-only model has no discrete pages to score. Its synchronized profile measured 404,951 positions per second, and its scheduler charge was 1.916 H100-hours.

| Difference at 268,435,456 positions | 16K causal loss | 4K minus 16K | Linked causal loss | Correct linked answers |
|---|---:|---:|---:|---:|
| S29 minus S36 | −0.0930 [−0.1899, −0.0054] | +0.0058 [−0.0067, +0.0186] | −3.7448 [−3.9951, −3.4936] | +221 |
| S30 minus S36 | −0.1483 [−0.2398, −0.0629] | −0.0043 [−0.0186, +0.0105] | −3.7561 [−4.0012, −3.5085] | +219 |
| S36 minus S34 | +0.1457 [+0.1088, +0.1782] | +0.0155 [+0.0005, +0.0305] | +0.1547 [+0.0900, +0.2309] | 0 |

S30 processed 11.75% fewer positions per second than S36 and consumed 0.389 additional scheduler H100-hours. Both lexical models improved 16K text loss and recovery relative to S36. Neither showed a clear improvement in how much the extra prefix helped ordinary text. The comparisons combine architecture and retrieval differences at one seed. The [paired record](ar-control-36.json) reproduced twice with SHA-256 `34b6e61ef3dcd73f6437ca196757967a94126aeb5debda229bc3b5309495d66d`.

## S37 sparse control

[S37](s37-sparse-s42.json) had the lowest 16K text loss and the highest synchronized training rate among the first 31 components. It used 199.68M parameters and processed 469,385 positions per second. Linked loss was 6.4109 nats, with 0/512 correct linked answers and no net single-key recoveries in either language. The scheduler charged 1.840 H100-hours.

| Difference at 268,435,456 positions | 16K causal loss | 4K minus 16K | Linked causal loss | Correct linked answers |
|---|---:|---:|---:|---:|
| S29 minus S37 | +0.6718 [+0.5955, +0.7406] | −0.0184 [−0.0294, −0.0074] | −3.3076 [−3.5749, −3.0238] | +221 |
| S30 minus S37 | +0.6165 [+0.5440, +0.6805] | −0.0285 [−0.0401, −0.0166] | −3.3188 [−3.5796, −3.0419] | +219 |
| S37 minus S34 | −0.6190 [−0.6682, −0.5756] | +0.0396 [+0.0278, +0.0527] | −0.2825 [−0.3311, −0.2322] | 0 |

S37 improved on S34 in both 16K loss and the context contrast. Its own 16K loss remained 0.0069 nats higher than 4K on identical suffixes. S30 had a 23.86% lower training rate and recovered more linked answers. These differences are descriptive at one seed. The [paired record](ar-control-37.json) reproduced twice with SHA-256 `1fb1f5680fab842b216b4dcec08297979a688b6f7e47058fe358e07d9a046c6f`.

## S38 hybrid control

[S38](s38-hybrid-s42.json) reached 6.0271 nats on 16K text and 6.4351 nats on linked answers. It recovered 0/512 linked answers and zero net single-key answers in English and Chinese. Its synchronized profile measured 310,590 positions per second and the scheduler charged 2.636 H100-hours. The hybrid subtracts selected writes. The screen trainer did not measure the subtraction audit for this control, so its numerical stability on that test remains unknown.

| Difference at 268,435,456 positions | 16K causal loss | 4K minus 16K | Linked causal loss | Correct linked answers |
|---|---:|---:|---:|---:|
| S29 minus S38 | +0.6553 [+0.5811, +0.7239] | −0.0206 [−0.0315, −0.0096] | −3.3318 [−3.6087, −3.0415] | +221 |
| S30 minus S38 | +0.6000 [+0.5295, +0.6646] | −0.0307 [−0.0419, −0.0193] | −3.3430 [−3.6109, −3.0639] | +219 |
| S38 minus S34 | −0.6026 [−0.6490, −0.5612] | +0.0418 [+0.0298, +0.0550] | −0.2583 [−0.2930, −0.2259] | 0 |

The hybrid read reduced text loss relative to the dense control. It remained 0.0047 nats worse at 16K than at 4K. S30 trained 15.07% faster and recovered 219 more linked answers. The [paired record](ar-control-38.json) reproduced twice with SHA-256 `0fbde19b6f09838dcaa3af7b16fca601a5b4386277f90d7fe605d4e889528b28`. The sparse and hybrid point estimates differ by 0.0164 nats on ordinary text. This table supplies no paired interval for that comparison.

## How much does the timing of the query explain?

On 40 intact bilingual development probes, changing the last eight key IDs never changed the first route. It changed the next ordered pair on **36 of 40** queries for each model. After the key became visible, neither model selected the evidence on most probes.

| Step-512 router | Candidate hits, first → next | Top two, first → next | Next English | Next Chinese | Next misses |
|---|---:|---:|---:|---:|---:|
| [S37 sparse](route-control-37.json) | 1 → 4 | 0 → 4 | 0/20 | 4/20 | 36/40 |
| [S38 hybrid](route-control-38.json) | 1 → 6 | 0 → 6 | 2/20 | 4/20 | 34/40 |

Both [replays](../../../experiments/icml2027/query_replay/README.md) used the trained embeddings and the original index at 16K. Each first-read count matched the corresponding GPU aggregate by language. With the next query every evidence page that entered the candidate list survived the top-two cutoff. The [follow-up protocol](../../../experiments/icml2027/query_coverage/DESIGN.md) compares complete and indexed search to locate the remaining misses. These CPU lookups supply no answer scores and do not affect the finalist ordering.

## Does the index find high-scoring pages?

We ranked the legal pages at each read by the same embedding similarity on CPU. Even exhaustive search missed all 40 evidence pages in the top two on the first read in each model. Using the next query on the original pool put the evidence in the top two for 27 S37 and 28 S38 prompts. With an unrelated key, only one next-read hit remained in each model.

The native search missed 23 of those high-ranking pages per model. **S37 lost 22 at the bucket lookup and one at the posting cap. S38 lost 21 at lookup and two at the cap.** The hybrid also found one lower-ranked page missed by the exhaustive pair. Later reranking alone cannot promote pages absent from the candidates. See the [reproduced counts and controls](../../../experiments/icml2027/query_coverage/README.md#what-the-trained-lookups-missed).

## More angular probes under one posting cap

[Probing the eight combinations of three weak bits](../../../experiments/icml2027/query_multiprobe/README.md#step-512-results) in each of four tables raised next-query hits from 4 to 11 for S37 and 6 to 11 for S38, out of 40. Each revised method lost three prior hits. The maximum number of posting slots remained 64 while bucket probes rose from four to 32. No policy retrieved the intended page on the earlier query. The [next development comparison](../../../experiments/icml2027/boundary_read/DESIGN.md) separates access to the visible key from the effect of the read on answer generation.
