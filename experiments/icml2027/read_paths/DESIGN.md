# Which part of the second query contributes to language modeling?

**31 December 2026. Fixed before running any component ablations on the 65K panel.** The trained [F2 reader](../cycle_four/reader.py) queries the same memory twice. The second query changes a linear read, an exact sparse read and a pointer score. Its three residual gates act after the first state update. The first two change decoder features. The third adds a bias to pointer logits, which can change the probability assigned to the copy branch. Disabling that correction leaves the original pointer active.

## Intervention

Use cycle-four seed-42 F2 at step 8,954 and, after all registered promotion gates, 10,882. Replay the [preassigned 110 future training members](../source_65/DESIGN.md), before their first scheduled packets. Use the original 16K and 65K views. Score all 256 terminal tokens in each view. Keep all weights, the writer, ordered addresses, first read, recurrent cell, decoder and observations fixed. Do not fit any coefficient. Run without access to confirmation or test cases.

Apply every subset of the three **second-query** corrections. Set a missing contribution's sigmoid gate to exactly zero by masking its second-call logit. Nothing changes on the first gate call. For each prefix verify that all eight variants choose the same ordered pages and see the same clean IDs. The empty subset must reproduce the independent one-round diagnostic. The full subset must reproduce the unmodified reader. Changing only the pointer correction must leave the decoder features and the distribution with copying disabled unchanged. Verify that the pointer bias at a given switch setting is independent of the other two switches. Verify prefix isolation by changing tokens unseen at offsets 0 and 11. Use the first pair in every domain for redundant checks. Fail closed on any inconsistency.

## Scoring

Use the CPU BF16 reader. Compute a separate FP64 vocabulary normalization and explicitly pool the posterior of every matching ID on both retrieved pages, including duplicates. Use 64-position output tiles. Preserve the original CPU FP32 score as a cross-study check at the full subset and compare exactly to the prior native per-position array. Record the numerical discrepancy against the FP64 score separately. On the first pair per domain compare the target formula to an independently normalized complete distribution under every subset. Require absolute differences below 0.00002 nats. Check every score for finiteness. No sample may be dropped or replaced.

## Estimands

For a set of enabled paths let its value be the reduction in teacher-forced NLL from the empty set. Compute a Shapley attribution for each path by averaging its marginal improvement over **all six** possible orders of enabling the paths. The three values must add to the full improvement at each target. Report paired 95% intervals for all three, the total and the loss increase from removing each path from the full reader. Also report all eight mean losses. The reduction in loss from adding only one path is distinct from its value after all interactions.

- Primary mechanism question is the **linear correction's attribution at 65K** and how it changes from 16K to 65K. A positive change alone cannot establish use of distant information. Require a positive level and contrast, both with lower bounds above zero, to describe a length-specific contribution on these inputs.
- Secondary estimates cover the other paths, pointer-disabled scores, the total second-read effect and all ablations. Use the same document pairs at both lengths and both eligible checkpoints. Report separately the very first position of each block and all later positions. Retain all domains, including the seven Chinese pairs.
- Resample the 55 reciprocal parent pairs within domain 10,000 times at seed 42 with their realized sample weights. These intervals are descriptive, without correction for multiple comparisons or repeated use of training data. No training-seed inference or architecture promotion is attached.

The [buffered donor test](../source_far/BOUNDARY.md) separately addresses prefix identity with local sparse pages fixed. The linear residual here uses a learned projection of the same state's readout. It can matter for ordinary prediction even if distant identity is of little use. A gate ablation on F2 cannot measure the training benefit of replacing F1. Any proposed simplification still needs retraining, cost measurement and matched language and retrieval checks.
