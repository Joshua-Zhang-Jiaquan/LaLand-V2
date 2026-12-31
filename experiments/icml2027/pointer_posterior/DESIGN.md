# A posterior over two page pairs with one decoder

**31 December 2026. Frozen before running the new pointer pair.** [Combining two complete readers](../address_state/README.md) reduced average F2 development loss by 0.00815 nats per target relative to the cued reader. A scalar that chooses just one reader before each block failed. The new question is whether soft evidence accumulation can work at the copy head while sharing the entire neural decoder. This is development research and uses no confirmation or benchmark cases.

## Construction

Use the same checkpoint, addresses and CPU BF16 inputs as [the late cue comparison](../cued_gate/LATE.md). The cued branch controls every writer, corrected linear background, neural sparse read, update of the second query, decoder and vocabulary projection. Preserve its hidden states and recent IDs. Give a second pointer access to the native two-page pair, using the same queries and gates, the alternate pages' actual values and IDs, and the original attention and span alignment formula. The second pointer has no effect on the neural memory. When the pairs agree the two predictions must match exactly. No additional parameter is fit.

Call the two normalized distributions A for cued and B for the alternate pointer. Both are a vocabulary and pointer mixture, with their own agreement-adjusted gate. Start each 256-target scoring suffix with log odds s of zero. Before token t assign probability

```text
P(y) = sigmoid(−s) A(y) + sigmoid(s) B(y)
```

After observing the realized token, update s by adding log B(y) minus log A(y). The model uses exactly one vocabulary distribution. It can combine the two vocabulary weights before adding the two lists of duplicate-pooled sparse corrections. On any fixed continuation the cumulative regret versus the better branch is at most log(2) nats. This is a bound for these two shared-decoder branches. The alternate pointer is different from the original native neural reader. Run static equal weights and resetting the odds before every 32-token block as controls. Report the alternate pointer alone as well.

## Checks before any development scoring

Run synthetic causal, duplicate-ID, normalization and branch-equivalence tests. Verify both real models on the first three documents of the original copy calibration training sample. Check a fresh decoder computation of the main branch, its cued bias reconstructed from captured queries, address chronology on both pairs, gate synchronization and unchanged branches. Compare sparse FP64 log probabilities with explicit dense duplicate pooling on at least one complete block per document. Require maximum absolute disagreement below 0.00002 nats for the normalized reference. Mutate the current and future tokens at a chosen offset and verify the probability vector at that offset and the earlier evidence are unchanged. If any check fails, investigate before measuring development performance.

## Scoring and decision

Use F2 at step 8,834 as primary. Apply the identical procedure to F1 at that step. Score **all** 60,416 tokens of the registered 236 development documents per reader. No selection on whether the pointer matches. Recheck both the first-slot and full-block mean of every baseline against the previous cued archive in the deployed arithmetic. Require the natural cued and 4K controls to reproduce. Use the same shared vocabulary logits in the two heads. Score the new mixture and its controls in FP64 probability arithmetic, reporting their differences from the deployed cued baseline and including the effect of the original normalization. Record the first slot of every block, later positions, gains by domain and counts of documents improved and worsened.

Primary is **FP64 cued minus posterior NLL** per target on F2. Use 10,000 paired document draws within domain, four equal groups of 59, seed 42. Report percentile intervals. Require a positive lower bound against cued, the deployed crop and native reader to call it a plausible context repair. Also require a positive lower bound for static minus posterior before crediting the loop. Require a positive lower bound against the 32-token reset for evidence that carrying the odds across blocks helps. Report both the full two-reader contrast and matched F1/F2 differences. If the primary fails, stop this variant. Do not tune priors or reset frequencies on this panel.

The reference should verify a single decoder and vocabulary projection per token per run. Count distinct redirected blocks and the upper bound on additional sparse addresses. An inference implementation would also need measured device cost, memory, retrieval integrity and independent samples. Timing the diagnostic in isolation is insufficient to establish a training or deployment speedup. Teacher-forced scores at 16K cannot establish recall at the longer curriculum lengths.
