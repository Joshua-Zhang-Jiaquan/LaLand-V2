# A conservative copy gate rejected every linked query in a second training packet

**Do not promote this gate.** On a separate Nex training packet the underlying pointer proposed all scored tokens correctly for 12,518 of 16,384 linked queries. Every one of those proposals was eligible, and all scored strictly below the single fixed threshold. The gate retained no linked proposals. It still activated on 4 of 3,072 ordinary documents. These results concern addresses and decisions. They do not measure the language model's exact-match rate.

[Design before fitting](../../../experiments/icml2027/copy_calibration/DESIGN.md) · [Reproduction commands](../../../experiments/icml2027/copy_calibration/README.md) · [Training aggregate](copy-calibration-training.json) · [Independent calculation](copy-calibration-reference.json)

## What was fitted

The [earlier two-reader experiment](SELECTOR.md) improved generated answers but raised loss on ordinary text. Here the base neural reader keeps one protected pair. The gate can activate an extra copy distribution over the first four tokens in a block. It sees overlap and order in the prefix. The rule requires all four proposed IDs, even for a shorter answer.

The fit included 16,044 complete linked proposals out of 16,384 and 6,831 complete plain proposals out of 24,576. There were 11,993 positives. The two independent CPU processes reproduced the same model bytes. The threshold used the third-highest document maximum on a separate calibration packet, floored at zero. A tie disables copying. The maximum spans the eight suffix blocks at 4K and 16K. There was no threshold sweep.

## What transferred to part-04609

| Constructed question | Queries | Complete proposals | All scored IDs correct | Accepted |
|---|---:|---:|---:|---:|
| Direct span | 6,592 | 6,538 | 6,396 | 0 |
| Related records | 4,080 | 4,037 | 3,740 | 0 |
| Latest revision | 2,448 | 2,423 | 2,382 | 0 |
| Arithmetic | 3,264 | 3,222 | 0 | 0 |
| Total | 16,384 | 16,220 | 12,518 | 0 |

| Ordinary text | Active documents at either length | Active 4K blocks | Active 16K blocks |
|---|---:|---:|---:|
| Calibration | 2 / 3,072 | 2 / 24,576 | 2 / 24,576 |
| Separate training packet | 4 / 3,072 | 3 / 24,576 | 3 / 24,576 |

The documents are paired across lengths, so the first column is a union. The calibration limit applied only to the first row. The observed difference of two documents is too small to draw a population conclusion. Both packets were used in earlier address studies. The frozen comparisons on development data remain separate.

## Precision and reproducibility

An initial all-ID equality check failed when switching the probability reduction to FP64. We preserved the actual FP32 reduction and independently reconstructed winners by keeping one column for each distinct ID. The recheck reproduced the threshold and counts using independent overlap features, Python integer scores and document grouping. A second calculation sums each ID's FP32 probabilities in double precision and compares them with the fallback.

| Packet | Slots | Different ID choices | Different proposal completeness | Different gate decisions |
|---|---:|---:|---:|---:|
| Calibration, ordinary | 196,608 | 4 | 0 | 0 |
| Separate training, ordinary | 196,608 | 16 | 4 | 0 |
| Separate training, linked | 65,536 | 0 | 0 | 0 |

Across changed slots, the largest deficit from a winning choice or tie was 7.81e−9 in probability. No changed ID was accepted. The calibration rank value stayed identical. This sensitivity check changes only the final probability reduction, leaving the learned FP32 addresses untouched. The threshold, eligibility and the original decisions were kept fixed. The 16,220 complete linked proposals had zero ties and zero scores above threshold.

| Commitment | SHA-256 |
|---|---|
| Two byte-identical fits | `f8763e0024d5485bcdf0057443bcc4ff008b1b1138b4a3b3e826e9354f6e1a6d` |
| Training aggregate | `7a65a9233dfe341d8f2cd19c18da933057c5e78898b1970b7b33b2d06f44d48b` |
| Reference calculation | `bfcae25cb8d4e4430ab6e1d571c56d2aaebf766a73b4699dca17d55ead50185e` |

These are exploratory measurements on training packets. They do not change the screening roster and cannot lock a finalist. The separate paired replay measures how much the protected route itself changes ordinary language and generation.

## Why a different cutoff cannot rescue this score

The [post hoc ordering diagnostic](../../../experiments/icml2027/copy_calibration/ORDERING.md) compared every calibration document's maximum eligible score with the highest score of a complete correct proposal. It used the same training packets and fixed model. [Aggregate results](copy-calibration-ordering.json) reproduced the positive third-ranked score. There were 2,428 calibration documents with at least one complete block.

| Correct proposals | Count | Calibration documents strictly above the best | Tied with the best |
|---|---:|---:|---:|
| Original fit | 11,993 | 56 | 0 |
| Separate training packet | 12,518 | 56 | 0 |

A nondecreasing accept/reject decision on this scalar must also accept every higher-scoring input. **Retaining even the best correct proposal requires activating at least 56 calibration documents**, exceeding the budget of two. This already holds on the fit packet. Distribution shift alone cannot explain the rejection. The result applies to this frozen ranking and these observations.

The second check asked whether identical inputs forced the conflict. For each correct eligible proposal, count calibration documents with at least one complete block sharing its exact 16-integer vector. Each document counts once across blocks and lengths.

| Correct proposals | No document | One | Two | At least three |
|---|---:|---:|---:|---:|
| Original fit | 11,360 | 625 | 8 | 0 |
| Separate training packet | 11,769 | 742 | 7 | 0 |

An identical vector appearing in three ordinary documents would rule out that proposal under any deterministic decision based solely on eligibility and those features. The count was zero in both packets. This leaves room to investigate how the score combines its inputs. It does not establish that another decision function can generalize or that many proposals can be accepted jointly within the budget. No alternative gate was fitted or selected.

The ordering aggregate's SHA-256 is `2f6dd6b8087736c851d4647ec3a540a06b181c38c6be58301a55dacabb0b9f92`.
