# How much of the flat causal model's lead survives removing the loop at inference?

[The eight training cells](../../../results/icml2027/screens/FACTORIAL.md) show a 16K loss improvement of 0.05530 nats for S30 over S29 after the same training exposure. S30 also recovered zero net English single keys and had 0.0354 nats higher loss per token at 16K than at 4K. [The frozen S21 answer study](../../../results/icml2027/screens/S21-LOOP.md) found an improvement from projection with no additional correct answers from either tied update. That model uses two stacks and masked decoding. We do not know whether the flat autoregressive model depends on the loop at inference. Register a separate exploratory comparison before running these interventions on either flat checkpoint. The historical results and the development panel are known.

## Frozen models and scope

Use the published step-512 seed-42 development checkpoints after 268,435,456 positions. [S30](../../../results/icml2027/screens/s30-flat-ar-loop-s42.json) has 200,198,305 parameters. [S29](../../../results/icml2027/screens/s29-flat-ar-s42.json) has 199,690,785. Both use a flat causal body, lexical retrieval, additive memory with exact-page correction and a trained copy head. Pin reports, checkpoint bytes, sidecars, source, panel, tokenizer and numerical environment. Use one CPU thread per process with BF16 autocast and FP32 weights. No updates, extra reader, retraining, prompt search, change to the 38 screens or access to held-out cases. Keep the standalone 524K diagnostic off.

## Paired interventions

Keep S30's clean prefix and its lexical and linear reads fixed. At every boundary build one history, one exact bank, one corrected background and one native two-update trajectory. Reuse these in all four predictions. Let `P` be the prefix plan, `z0` the sum of the projected plan and a projection of the mean of all valid exact values, and `A` the trained normalization and output map. Evaluate bypass `P`, projection `P + A(z0)`, one update `P + A(z1)` and the native two `P + A(z2)`. The bank is shared. The copy distribution can change with decoder activations. No intervention writes into subsequent history.

Preserve the original flat decoder's internal right shift and causal attention. Use time index one and the native vocabulary and pointer projection chunks. Compare native one and two plus independent projection and bypass constructions on generated inputs in FP32 and BF16. Check the causal boundary with current and future token mutations, carry immutability, ordered page identity and reference plan equality. Check native text scores on the first pair per domain and length. Check native generation, first logits and causal loss on the first linked question per language and the first intact and removed key per language. Stop to investigate discrepancies. Keep extra verification outside the estimates.

## Primary and secondary outcomes

The primary is **S30 two minus one causal suffix NLL at 16,384 positions**. An upper paired 95% endpoint below zero indicates a conditional benefit on this checkpoint. A lower endpoint above zero indicates harm. Otherwise leave the sign unresolved. Report all five paired contrasts and norms in the [earlier fixed-weight design](../loop_effect/DESIGN.md), including project minus bypass, one minus project, two minus projection and two minus bypass. Report ordinary full loss and first-slot loss at both lengths, plus their 4K-minus-16K differences. Include the effect of depth on this context difference. Shorter input retains exactly the same 256 suffix tokens.

* Ordinary text uses the original 256 development documents in fixed order. Each domain contributes 64 documents. Use batches of two. Each document contributes eight blocks. Preserve each of the eight first slots within the full loss too. Report average decoder plan RMS and RMS changes using actual differences reduced in FP64.
* For answers, use the four S30 conditions only. Complete four greedy AR slots before exposing the target. Score the first three or four reference tokens separately using only the preceding correct IDs. Use the 512 linked questions in 32 documents, and 40 intact and 40 removed single-key trials. Report first-token and complete-answer accuracy, causal answer NLL and per-comparison gains, losses and ties. Include intact minus removed and both languages. A greedy exact answer requires a correct first ID.

## Relating the interventions to training

Score S29 independently on the same ordinary text using the native CPU scoring function and identical lengths, order, numerical settings and suffix. Validate the source and suffix identities before joining these observations to S30. With `B` the S29 score, decompose the observed two-minus-B difference within each document into

`(two − one) + (one − project) + (project − bypass) + (bypass − B)`.

Verify the identity over both lengths, their difference and all bootstrap replicates. Report all terms for full and first-slot loss and paired 95% intervals. The last term includes trained weights and any differences at initialization. It cannot isolate a training benefit from the repeated computation. Keep the published GPU results separate. Do not divide by a noisy total or attribute a percentage of learning to a cell.

## Statistical and operational checks

Use the original [S21 sampling design](../loop_effect/DESIGN.md#uncertainty-and-limits). Each panel starts a fresh PCG64 stream seeded 20261230. Use 10,000 paired whole-document draws, stratified by domain for ordinary text, by language and task for linked queries and by language for the single-key comparison. Preserve the same draw across conditions and lengths. Pool causal answer loss by scored tokens. Use linear percentile intervals and report adverse or unresolved outcomes. Independently reproduce estimates and intervals from sealed document sums. Verify each packet's identities, complete coverage and progress receipt on restart. Publish aggregate records only.

These intervals measure variation under resampling of the same development documents. They do not cover model selection, training-seed variation or multiplicity. Neither cross-stack results nor the decomposition are an equal-compute comparison, a test of long-distance recovery or a decision to remove the cell. Keep the registered screening, finalist and confirmation criteria unchanged.
