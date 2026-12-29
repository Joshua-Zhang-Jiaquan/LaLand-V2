# When does a repeated overlap pattern identify a correct copy?

[Fixed training protocol](../../../experiments/icml2027/signature_gate/DESIGN.md) · [Aggregate](signature-gate.json) · [Reproduction](../../../experiments/icml2027/signature_gate/README.md) · [Independent arithmetic checks](../../../experiments/icml2027/signature_review/review.py)

**The count table accepted 5,210 correct proposals and five wrong ones on 16,384 linked questions.** The affine rule accepted none. That is a paired gain of 31.80 percentage points in correct proposals per question. The table retained 41.90% of the 12,434 correct complete proposals. All 5,215 acceptances used only 16 distinct feature patterns. A repeated synthetic format could account for the result.

This exploratory comparison uses three **training** packets. It measures IDs proposed by a fixed address reader. We did not run a decoder, generate answers, measure neural loss or promote a rule. The 38-screen roster and the previous development replay are unchanged.

## Same prefix, same examples, different decision

After the [earlier ordering failure](CALIBRATION.md#why-a-different-cutoff-cannot-rescue-this-score), we fixed the [design at 9a9eb6b](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/9a9eb6b0aea910e9b223299614abd15dfecf233cdcd4bfc1f87177641165e92c). Both scores used the same protected page pair, reader and 16 integer prefix measurements. Each score required four proposed IDs, even for a short answer. We judged correctness only on the scored positions. The table used the smoothed positive fraction for identical measurements. The other rule used a logistic fit. Each rule had its own threshold fixed using the same predeclared rank.

| Packet | Role | Packed rows | Distinct source documents | Distinct content hashes | Distinct prefix hashes |
|---|---|---:|---:|---:|---:|
| part-01025 | Fit | 4,096 | 27,306 | 27,306 | 27,306 |
| part-03329 | Calibration | 4,096 | 29,524 | 29,524 | 29,524 |
| part-06401 | Final training replay | 4,096 | 28,631 | 28,631 | 28,631 |

Every pair of packets had zero shared packed row hashes, member document IDs, content hashes or prefix hashes. This check cannot exclude common task formats. The fit had 64,253 scored labels, 16,210 complete linked proposals and 5,489 complete ordinary blocks. Of these proposals 12,542 were positive. The resulting 7,043 table entries would occupy 140,860 bytes at 20 bytes per entry, excluding the index and implementation overhead. No serving throughput was measured.

Of 3,072 ordinary calibration rows, 2,501 had at least one complete block. For each rule two document maxima exceeded the cutoff and one tied it. Ties disable copying. Both independent fit files matched byte for byte before we opened the third packet.

## Which proposals survived?

The final packet had 64,302 scored labels. In the first four rows below each question belongs to exactly one task. The first-query row is a separate slice. The last two rows partition the 16,192 complete proposals by whether their 16 measurements occurred together in the fit.

| Slice | Questions | Complete | Correct complete | Table correct | Table wrong |
|---|---:|---:|---:|---:|---:|
| Span | 6,592 | 6,537 | 6,366 | 2,166 | 0 |
| Related | 4,080 | 4,013 | 3,697 | 2,093 | 5 |
| Arithmetic | 3,264 | 3,220 | 0 | 0 | 0 |
| Update | 2,448 | 2,422 | 2,371 | 951 | 0 |
| **All** | **16,384** | **16,192** | **12,434** | **5,210** | **5** |
| First query per row | 1,024 | 1,012 | 791 | 316 | 0 |
| Seen pattern | 14,509 | 14,509 | 11,418 | 5,210 | 5 |
| Unseen pattern | 1,683 | 1,683 | 1,016 | 0 | 0 |

The affine rule accepted zero correct and zero incorrect proposals in every slice. All paired changes are additions by the table, with no shared acceptances or losses. Of the 5,215 accepted proposals, 99.90% were correct on scored IDs. Every accepted pattern appeared on at least eight distinct fit rows. Neither the one-row group nor the group supported by two to seven rows contributed any acceptances. The lookup always abstains for unseen patterns. The 16 questions within each packed row share history, so treating them as independent trials would overstate precision.

The first question alone gave 316 correct acceptances out of 1,024. Earlier questions within a row are therefore unnecessary for some of the gain. Arithmetic has a different limitation. The reader supplied **zero** fully correct arithmetic proposals. Changing only the decision to copy cannot recover those answers.

## Ordinary text and the cost of mixing

Across lengths the table activated on **one** of 3,072 ordinary rows, meeting the calibration target of at most two. The affine rule activated on **three**, missing the target. Those two sets had no shared rows. Counts below use eight blocks per row, 24,576 blocks per length. The activated blocks were disjoint across the two rules at each length. For both rules, the number of activated documents matched the number of activated blocks at each length.

| Prefix | Eligible seen / unseen | Table blocks | Affine blocks | Table ceiling | Affine ceiling |
|---|---:|---:|---:|---:|---:|
| 4,096 | 488 / 5,276 | 1 | 3 | 0.00000353 | 0.00001058 |
| 16,384 | 530 / 5,575 | 1 | 2 | 0.00000353 | 0.00000705 |

All table activations were on seen patterns and all affine activations on unseen ones. A half-strength mixture can add at most log(2) nats on each of four affected positions. Each ceiling is `4 × log(2) × activated blocks / (3072 × 256)` nats per suffix token relative to the **same protected neural route**. It excludes the cost of changing the route itself. We do not know whether the net change in neural loss would be positive or negative.

## Verification record

The implementation at `a1dc899` was frozen before fitting. One initial fitting attempt stopped with signal 15 during memory pressure and produced no fit. Two complete fresh fits then agreed. Two independent full aggregate replays also agreed byte for byte. The public arithmetic checker verifies the source and inventory commitments, paired counts, denominators, eligibility, support, targets and ceilings without the private learned rules. The original package passed 13 checks and the independent checker passed 17.

| SHA-256 | Value |
|---|---|
| Source identity | `3a9321506709bb0f9a810d07c0c0f60271f63c9a96808ff1eadc6c0a1a713c71` |
| Both private fits | `ce5626712e5b95b8c7bb80e7477670773b291acf5100cfd63727fb6272ef32bf` |
| Both replay aggregates | `2edc5a4d59dcfa3e79c4f9da8cf9c77dd6d7db6235d56f22238ca1baf2aad47e` |

This result supports investigating whether the repeated patterns help a neural reader. The same comparison cannot establish generalization to unseen task structures, the value of H/L or state loops, or recovery beyond 262K. No development, confirmation or test data entered these fits or replays.

## Follow-up on placement

A [paired training intervention](POSITION.md) kept the 16 features and original retrieval fixed. On 3,433 eligible questions the lookup gate accepted the same 2,389 before and after a one-token displacement. All were correct in the original position and all were wrong after displacement. This limits what the high precision on the original packet establishes.

## Generation on a separately registered panel replay

On the same protected S17 reader, the [frozen lookup](../../../experiments/icml2027/signature_dev/README.md#generated-answers) improved exact answers from 210 to 276 out of 512. The paired affine comparator never activated. The lookup enabled 144 copies, all with correct address proposals. It retained 64 of the 119 related-key answers possible with always mixing. The original single-key net stayed at 4/40. This separate post hoc development analysis does not modify the training study.
