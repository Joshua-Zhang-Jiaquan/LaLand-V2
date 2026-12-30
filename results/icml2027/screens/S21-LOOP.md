# Does computing the state twice improve answer recovery?

**No change in answer correctness was detected from either update on this frozen checkpoint.** With just the projected state, one update or two updates, S21 recovered 242/512 linked answers, 6/40 intact single keys and 0/40 after removal. We checked the correctness of each presentation. Neither the first-ID flag nor the exact-answer flag changed on any of the 592 presentations across those three conditions. This does not imply identical logits or identical wrong answers.

At 16K, the second update changed ordinary text loss by **−0.00000031 nats/token**. Its paired 95% interval ran from −0.00003165 to +0.00003056. The primary result leaves the direction unresolved. This test changes inference on one trained model. Training with fewer updates remains a separate question.

[Registered design](../../../experiments/icml2027/loop_effect/DESIGN.md) · [Frozen checkpoint](s21-local-s42.json) · [Full generation results](s21-loop-generation.json) · [Paired correctness changes](s21-loop-transitions.json) · [Reproduction](../../../experiments/icml2027/loop_effect/README.md)

## Same weights, same pages

This read-only CPU BF16 study used the step-512 local S21 model with 200,198,305 parameters. Each boundary shares one clean prefix, one exact bank, one additive background, the trained pointer and the same four token reveals. Bypass removes the entire state residual. Projection restores the projected plan and retrieved-value summary through the trained output map without applying the tied recurrent cell. One and two apply that cell once or twice. The model was trained with two.

| Inference intervention | Linked first / 512 | Linked exact / 512 | Linked answer NLL | Intact first / 40 | Intact exact / 40 | Intact answer NLL |
|---|---:|---:|---:|---:|---:|---:|
| Bypass residual | 324 | 242 | 2.965945 | 5 | 4 | 4.750794 |
| Projection only | 327 | 242 | 2.957337 | 7 | 6 | 4.602585 |
| One update | 327 | 242 | 2.957416 | 7 | 6 | 4.602822 |
| Two updates | 327 | 242 | 2.957478 | 7 | 6 | 4.602911 |

Linked answers contributed 1,999 scored tokens from 32 documents. All four variants recovered the same 123 spans and 119 updates and zero indirect or arithmetic answers, each task out of 128. For the intact keys, the projection added one correct English answer and one correct Chinese answer, reaching 2/20 and 4/20 respectively. Its five-point improvement over bypass has a paired 95% interval of [0, 12.5] points. All removal conditions had zero correct first tokens and complete answers.

## Where loss changed

| Comparison | Linked causal NLL change, nats per token | Paired 95% interval |
|---|---:|---:|
| Projection minus bypass | −0.008608 | [−0.014701, −0.003458] |
| One minus projection | +0.000079 | [−0.000175, +0.000332] |
| Two minus one | +0.000062 | [−0.000111, +0.000228] |
| Two minus projection | +0.000140 | [−0.000034, +0.000315] |
| Two minus bypass | −0.008467 | [−0.014564, −0.003288] |

Lower is better. Projection minus bypass also reduced intact single-key loss by 0.14821 nats [0.10002, 0.19854] in the improvement direction. For two minus one, that same loss changed by +0.000089 [−0.000423, +0.000618]. These likelihood comparisons use correct preceding answer tokens. They are separate from generating the complete answer.

The projection accounts for the observed linked loss reduction. Its input includes the learned prefix plan and the retrieved-value summary. This intervention cannot tell which input matters more. The truncated variants were never trained separately. A small marginal effect at inference does not establish that the learned cell was unnecessary during training. Keep the registered recurrent, persistent, latent and single-pass comparisons intact.

## Ordinary text

The [text record](s21-loop-text.json) covers 256 documents, 64 each in English, Chinese, mathematics and QA. Both lengths use the same 65,536 scored suffix tokens. Loss is in nats/token. Each interval uses 10,000 paired draws within domains.

| Plan | 4K loss | 16K loss | 4K minus 16K | 16K first-slot loss |
|---|---:|---:|---:|---:|
| Bypass | 7.01750164 | 7.02605995 | −0.00855831 | 6.45175 |
| Projection | 7.01545648 | 7.02488324 | −0.00942676 | 6.46338 |
| One | 7.01546894 | 7.02488550 | −0.00941656 | 6.46333 |
| Two | 7.01543721 | 7.02488518 | −0.00944798 | 6.46336 |

| Paired change | 4K loss with 95% interval | 16K loss with 95% interval |
|---|---:|---:|
| Two minus one | −0.00003173 [−0.00006423, +0.00000072] | −0.00000031 [−0.00003165, +0.00003056] |
| Two minus projection | −0.00001928 [−0.00005250, +0.00001475] | +0.00000194 [−0.00003044, +0.00003501] |
| Two minus bypass | −0.00206443 [−0.00322154, −0.00104821] | −0.00117477 [−0.00256159, +0.00005973] |
| One minus projection | +0.00001245 [−0.00002231, +0.00004531] | +0.00000226 [−0.00002526, +0.00003064] |
| Projection minus bypass | −0.00204516 [−0.00320341, −0.00102576] | −0.00117671 [−0.00256256, +0.00005731] |

All four domain intervals for the primary contrast included zero. The change in 4K minus 16K loss for two versus one was −0.00003142 [−0.00007508, +0.00001165]. At 16K, adding the projection raised loss on the first slot of each block by 0.01163 [0.00720, 0.01607]. The average input RMS at 16K was 1.31595 for the bypass plan. The RMS of the successive changes was 0.43000 for projection, 0.00224 for one and 0.00222 for two. These measurements support keeping projection alone as an explicit control when testing a new loop.

## Checks

Both completed text packets contain all 128 registered two-document batches per length. The shorter run resumed from a verified progress digest after CPU interruptions. Two separate reviews agreed byte for byte and each reproduced 310 estimates and intervals from the scored rows. The [public text validator](../../../experiments/icml2027/loop_results/text.py) accepts SHA-256 `08fd4f6249562f3f82fc5302e40490dd96af3c7c7f3c2af974d6bd139027aaa7`. The ten aggregate tests passed.

Both fresh reviews agreed byte for byte. A second calculation using direct document indexing reproduced 432 estimates and intervals in each review. The comparison resampled 10,000 times within the original language and task strata. The [public validator](../../../experiments/icml2027/loop_results/generation.py) recomputes cell differences, verifies the document and token accounting, and checks the gains and losses against each arm's margins. Seven generated or mutation tests passed. The transition counts were reconstructed twice from the authenticated generation packet. Only aggregate evidence is published.

* Completion SHA-256 `d3bca0f97306ae24ab2c77e0553592f576141c69362a2fa68a59cb33a7326892`
* Reviewed generation SHA-256 `e9f426744cc0a466a01408dd92713496dd8caf6f7fa6e7a057cc9f711993fb7b`
* Correctness transition SHA-256 `34536bec68c17ef591aafb1bd31a9a37529e3df1534d5b3d342af1553304e135`
