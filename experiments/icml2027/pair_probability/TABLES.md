# Likelihood from two selected pages

[Registered design](DESIGN.md) · [Reproduction](README.md)

The primary additive minus aligned difference was **+0.664953 nats per answer** on the 12 original four-record layouts. Aligned had lower loss on 12, higher loss on 0 and tied on 0. Each head received 192 steps on the same 768 generated examples with one 96-way cross-entropy update per quartet. No neural weights changed.

## Probability and ranking

NLL uses all 96 IDs. P is the geometric mean probability of the observed token. Greedy counts correct top IDs with ties going to the lowest ID. Strict counts rows where the target outranks the other frequent answer. Near counts absolute margins up to 1e-12, which can include strict wins. Complete requires success on every row in a group. Each two-record quartet has four rows and each four-record layout has 16 rows across four archive assignments and four questions.

| Panel | Head | NLL | P | Greedy | Strict | Near | Complete | Complete strict |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original four | Additive | 0.694972 | 0.499089 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Original four | Aligned | 0.030019 | 0.970427 | 192/192 | 192/192 | 0/192 | 12/12 | 12/12 |
| Original four | Shifted | 0.695677 | 0.498737 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Original four | Cross | 0.390416 | 0.676775 | 176/192 | 176/192 | 0/192 | 6/12 | 6/12 |
| Two at 640 | Additive | 0.694935 | 0.499107 | 48/96 | 0/96 | 96/96 | 0/24 | 0/24 |
| Two at 640 | Aligned | 0.029988 | 0.970458 | 96/96 | 96/96 | 0/96 | 24/24 | 24/24 |
| Two at 640 | Shifted | 0.695741 | 0.498705 | 48/96 | 0/96 | 96/96 | 0/24 | 0/24 |
| Two at 640 | Cross | 0.400688 | 0.669859 | 84/96 | 84/96 | 0/96 | 18/24 | 18/24 |
| Two at 1,280 | Additive | 0.694935 | 0.499107 | 48/96 | 0/96 | 96/96 | 0/24 | 0/24 |
| Two at 1,280 | Aligned | 0.029988 | 0.970458 | 96/96 | 96/96 | 0/96 | 24/24 | 24/24 |
| Two at 1,280 | Shifted | 0.695741 | 0.498705 | 48/96 | 0/96 | 96/96 | 0/24 | 0/24 |
| Two at 1,280 | Cross | 0.400688 | 0.669859 | 84/96 | 84/96 | 0/96 | 18/24 | 18/24 |
| Fresh | Additive | 0.694895 | 0.499127 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Fresh | Aligned | 0.030024 | 0.970423 | 192/192 | 192/192 | 0/192 | 12/12 | 12/12 |
| Fresh | Shifted | 0.695682 | 0.498734 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Fresh | Cross | 0.406261 | 0.666136 | 170/192 | 170/192 | 0/192 | 4/12 | 4/12 |
| Common | Additive | 0.694895 | 0.499127 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Common | Aligned | 0.030024 | 0.970423 | 192/192 | 192/192 | 0/192 | 12/12 | 12/12 |
| Common | Shifted | 0.695713 | 0.498719 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Common | Cross | 0.406261 | 0.666136 | 170/192 | 170/192 | 0/192 | 4/12 | 4/12 |
| Split | Additive | 0.694895 | 0.499127 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Split | Aligned | 0.856021 | 0.424849 | 96/192 | 96/192 | 0/192 | 0/12 | 0/12 |
| Split | Shifted | 0.695706 | 0.498722 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Split | Cross | 0.406261 | 0.666136 | 170/192 | 170/192 | 0/192 | 4/12 | 4/12 |
| Unseen | Additive | 0.695867 | 0.498642 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Unseen | Aligned | 0.856151 | 0.424794 | 96/192 | 96/192 | 0/192 | 0/12 | 0/12 |
| Unseen | Shifted | 0.695722 | 0.498714 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Unseen | Cross | 0.727717 | 0.483010 | 96/192 | 96/192 | 0/192 | 0/12 | 0/12 |
| Distractors | Additive | 0.694080 | 0.499534 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Distractors | Aligned | 0.197156 | 0.821062 | 174/192 | 174/192 | 0/192 | 3/12 | 3/12 |
| Distractors | Shifted | 0.695654 | 0.498748 | 96/192 | 0/192 | 192/192 | 0/12 | 0/12 |
| Distractors | Cross | 1.130156 | 0.322983 | 96/192 | 96/192 | 0/192 | 0/12 | 0/12 |

## Matched loss comparisons

Each cell shows the first head's NLL minus the second's, followed by counts of positive, negative and tied differences over whole layouts or quartets. Positive favors the second head. Gains within 1e-12 of zero count as ties.

| Panel | Additive − aligned | Additive − cross | Shifted − aligned |
|---|---:|---:|---:|
| Original four | +0.664953 (12/0/0) | +0.304555 (12/0/0) | +0.665658 (12/0/0) |
| Two at 640 | +0.664948 (24/0/0) | +0.294247 (24/0/0) | +0.665753 (24/0/0) |
| Two at 1,280 | +0.664948 (24/0/0) | +0.294247 (24/0/0) | +0.665753 (24/0/0) |
| Fresh | +0.664871 (12/0/0) | +0.288633 (12/0/0) | +0.665659 (12/0/0) |
| Common | +0.664871 (12/0/0) | +0.288633 (12/0/0) | +0.665689 (12/0/0) |
| Split | -0.161126 (0/12/0) | +0.288633 (12/0/0) | -0.160315 (0/12/0) |
| Unseen | -0.160284 (0/12/0) | -0.031851 (0/12/0) | -0.160429 (0/12/0) |
| Distractors | +0.496924 (12/0/0) | -0.436076 (0/12/0) | +0.498497 (12/0/0) |

## Query changes at fixed archive

The first two counts require four correct answers at a fixed question or archive. Each edge changes one name, flipping the target, or two names, preserving it. Flips count changes to the greedy ID. Edges overlap.

| Panel | Head | Question | Archive | One name, flips | Both correct | Two names, flips | Both correct |
|---|---|---:|---:|---:|---:|---:|---:|
| Original four | Additive | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Original four | Aligned | 48/48 | 48/48 | 192/192 | 192/192 | 0/96 | 96/96 |
| Original four | Shifted | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Original four | Cross | 40/48 | 32/48 | 160/192 | 160/192 | 16/96 | 80/96 |
| Fresh | Additive | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Fresh | Aligned | 48/48 | 48/48 | 192/192 | 192/192 | 0/96 | 96/96 |
| Fresh | Shifted | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Fresh | Cross | 37/48 | 28/48 | 148/192 | 148/192 | 18/96 | 76/96 |
| Common | Additive | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Common | Aligned | 48/48 | 48/48 | 192/192 | 192/192 | 0/96 | 96/96 |
| Common | Shifted | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Common | Cross | 37/48 | 28/48 | 148/192 | 148/192 | 18/96 | 76/96 |
| Split | Additive | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Split | Aligned | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Split | Shifted | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Split | Cross | 37/48 | 28/48 | 148/192 | 148/192 | 18/96 | 76/96 |
| Unseen | Additive | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Unseen | Aligned | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Unseen | Shifted | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Unseen | Cross | 0/48 | 0/48 | 64/192 | 32/192 | 40/96 | 28/96 |
| Distractors | Additive | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Distractors | Aligned | 39/48 | 30/48 | 156/192 | 156/192 | 18/96 | 78/96 |
| Distractors | Shifted | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |
| Distractors | Cross | 0/48 | 0/48 | 0/192 | 0/192 | 0/96 | 48/96 |

## Access and fit size

The four independent fits share one lexical selection per input. Allocated FP64 scalars include 96 intercepts. Coordinates count the feature keys encountered during fitting, including keys with zero final weight.

| Head | Coordinates | FP64 scalars | Fitting visits | Distinct per forward |
|---|---:|---:|---:|---:|
| Additive | 82 | 7,968 | 24,576 | 29.83 |
| Aligned | 1,283 | 123,264 | 12,288 | 15.99 |
| Shifted | 1,530 | 146,976 | 12,288 | 15.99 |
| Cross | 3,369 | 323,520 | 196,608 | 242.18 |

The second column counts retrievals of both requested pages. Misses still count toward scores. Each head shows mean visits / distinct active keys per forward before weight lookup, including unseen keys. These counts omit retrieval, sorting, softmax and update costs. They cannot establish speed.

| Panel | Both pages | Additive | Aligned | Shifted | Cross |
|---|---:|---:|---:|---:|---:|
| Fitting | 768/768 | 32.0 / 29.83 | 16.0 / 15.99 | 16.0 / 15.99 | 256.0 / 242.18 |
| Original four | 192/192 | 32.0 / 29.65 | 16.0 / 15.98 | 16.0 / 16.00 | 256.0 / 240.18 |
| Two at 640 | 96/96 | 32.0 / 29.83 | 16.0 / 16.00 | 16.0 / 15.96 | 256.0 / 244.06 |
| Two at 1,280 | 96/96 | 32.0 / 29.83 | 16.0 / 16.00 | 16.0 / 15.96 | 256.0 / 244.06 |
| Fresh | 192/192 | 32.0 / 29.77 | 16.0 / 15.98 | 16.0 / 15.96 | 256.0 / 241.47 |
| Common | 192/192 | 32.0 / 29.77 | 16.0 / 15.98 | 16.0 / 15.97 | 256.0 / 241.47 |
| Split | 192/192 | 32.0 / 29.77 | 16.0 / 15.98 | 16.0 / 15.98 | 256.0 / 241.47 |
| Unseen | 192/192 | 32.0 / 29.77 | 16.0 / 15.98 | 16.0 / 15.96 | 256.0 / 241.47 |
| Distractors | 192/192 | 32.0 / 27.23 | 16.0 / 15.82 | 16.0 / 15.94 | 256.0 / 218.04 |

## Scope and uncertainty

All four-record views use 1,280 visible tokens. Common moves both values to the same new slot. Split moves them to different slots. Their preserved feature counts give dependent checks. Unseen uses new value IDs with zero fitted coefficients. Distractors adds both familiar IDs to each source page.

The original cases are reused development examples. Both lengths share 24 two-record families. Fresh and its four variations share just 12 new layouts. A single fixed seed gives no estimate of training variability. Paired counts are descriptive. The aggregate cannot recover group loss dispersion or support bootstrap intervals. No panel was used for model selection.

A high rank can coexist with low probability. Concentrating mass on two labels can improve NLL even with ties. Familiar ID pairs permit memorization. This synthetic readout bypasses the recurrent model and does not establish natural-language transfer or long-context reasoning.

The capture used PyTorch 2.8.0a0+5228986c39.nv25.06 on CPU. The report recomputes 2,112 lexical selections and feature counts from generated inputs. The external digest binds the recorded fit fingerprints, scores and audit counts for 27 quartets. Report replay performs no fitting or neural inference.

Aggregate SHA-256 `537c617fbb048aa9b9e805e5bec7b4cef566f001ec65b7a3c7545414a0ab93f8`
