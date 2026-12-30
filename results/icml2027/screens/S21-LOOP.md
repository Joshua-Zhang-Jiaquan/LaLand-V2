# Does computing the state twice improve answer recovery?

**No change in answer correctness was detected from either update on this frozen checkpoint.** With just the projected state, one update or two updates, S21 recovered 242/512 linked answers, 6/40 intact single keys and 0/40 after removal. We checked the correctness of each presentation. Neither the first-ID flag nor the exact-answer flag changed on any of the 592 presentations across those three conditions. This does not imply identical logits or identical wrong answers.

The primary outcome is **two minus one in ordinary 16K causal NLL**. That measurement remains open. The answer comparison cannot settle the role of iterative computation in language modeling or in training.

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

## Checks

Both fresh reviews agreed byte for byte. A second calculation using direct document indexing reproduced 432 estimates and intervals in each review. The comparison resampled 10,000 times within the original language and task strata. The [public validator](../../../experiments/icml2027/loop_results/generation.py) recomputes cell differences, verifies the document and token accounting, and checks the gains and losses against each arm's margins. Seven generated or mutation tests passed. The transition counts were reconstructed twice from the authenticated generation packet. Only aggregate evidence is published.

* Completion SHA-256 `d3bca0f97306ae24ab2c77e0553592f576141c69362a2fa68a59cb33a7326892`
* Reviewed generation SHA-256 `e9f426744cc0a466a01408dd92713496dd8caf6f7fa6e7a057cc9f711993fb7b`
* Correctness transition SHA-256 `34536bec68c17ef591aafb1bd31a9a37529e3df1534d5b3d342af1553304e135`
