# Does the identity of a long prefix matter after controlling for window length?

All four readers lost accuracy by point estimate when moving from 4,096 to 65,536 tokens on the constructed language panel at step 8,954. The primary reader F2 incurred 0.02989 nats of extra loss. This motivates a paired, exploratory mechanism test on the **same development observations**. No new training or task selection. The design is fixed before examining member lengths or scoring any substitutions.

## Inputs

Use cycle-four F2, seed 42, step 8,954, and all 40 existing constructed language rows. Reproduce the private release, per-row source, target, byte and model commitments. Pair adjacent IDs within each language (0 with 1, 2 with 3, and so on). For each ordered target, replace the leading 61,440 tokens of its 65,536-token crop with the corresponding part of its partner. Leave the entire final 4,096 tokens unchanged, including the final 256 targets. Do this in both directions. Keep the 40 reciprocal examples as 20 disjoint clusters. No target-dependent pairing.

The control changes the content of the distant history at equal width, position and computation. It may also break discourse continuity or mix unrelated topics. The release concatenates same-language source documents. Count how many targets and complete 4K or 65K crops come from one member. Classify final 256-token suffixes as crossing a member boundary, sharing a single member with at most 4,096 total tokens at the end of the stream, or sharing a single member that extends into the remote portion. These classes use only the registered member lengths. Keep all rows for the primary result. Summarize membership subgroups descriptively even when tiny. Do not infer that any individual pair is relevant or irrelevant from member lengths.

## Locked contrasts

Use a single CPU thread and uncached BF16 autocast. Reuse each remote commit at its native 4,096-token boundaries. Check equivalence with direct prefill on a representative original input in each language. Verify checkpoint and data, finite values and agreement of all 4K and original full-window scores with the trainer. Report the CPU to GPU discrepancy. Quarantine if mean absolute NLL discrepancy over rows exceeds 0.02 nats at either width or a single row exceeds 0.1. Preserve all errors and investigate before interpretation.

1. **Primary**. Compare the original full window against the donated full window. Average donor NLL minus original NLL. Positive favors the original. The identity test has 20 clusters. Report 10,000 paired whole-cluster bootstrap draws with replacement stratified by language, seed 42, and an exact paired sign-flip sensitivity analysis on the 20 cluster means. Treat the latter as a symmetry reference. Assignment is deterministic, so no randomized causal guarantee applies.
2. Estimate 4K NLL minus full NLL separately within each world, for all slots, first slot and later slots. The same 4K reference must serve both worlds.
3. At each long width, keep all encoded tokens and replace only the selected addresses with those from the 4K context, translated by 3,840 pages. Call this condition C. Recompute the plan, sparse read and surviving linear background. Denote the regular 4K and 65K conditions S and L. Score live and pointer-disabled decodes at each condition. Also score S and C with linear access disabled at the target blocks and pointer disabled. This zeros the global read in the plan and the decoded background, retaining their trained projections, local features and the forced sparse pages.

For G = S − L, decompose the measured difference exactly in nats using the following order. Subscript off disables the pointer. Subscript off,zero also disables access to the linear summary.

| Component | Definition |
|---|---|
| Copy interaction | G − (S_off − L_off) |
| Address interaction | C_off − L_off |
| Linear access at fixed addresses | S_off − C_off − R |
| Residual, including positions and differences in written features | R = S_off,zero − C_off,zero |

Check conservation for every target and for the difference between worlds. Pair all summaries on the same resampled clusters. The decomposition is order-dependent. It does not isolate all interactions or identify what the architecture would learn if retrained without one path. Report the rate of changed addresses and exact first-slot support separately from the loss. Pairing, intervention order and selection of F2 remain fixed. A positive prefix identity benefit alone cannot establish improved long-context language modeling over 4K.
