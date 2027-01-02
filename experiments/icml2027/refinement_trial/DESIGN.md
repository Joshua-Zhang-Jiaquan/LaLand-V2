# Does the second F2 query add anything once the external reader is present?

## Frozen comparison

Keep the original seed-42 flat F2 weights at 10B positions, step 11,778. Score the [same 64 development documents](../context_trial/DESIGN.md) and final 256 accepted tokens at both 4,096 and 16,384 positions. The existing original F2 transfer result is known. Score the intervention only after recording this protocol.

The F2 [residual reader](../cycle_four/reader.py) updates the latent state and pointer bias using differences between the second and first reads. Suppress both differences with one read at inference, keeping the trained first query, gates, writer, alignments and pointer. Apply the intervention to the entire prefix as well as the suffix. Recapture the contextual features, activations and all probability terms. Use identical frozen reader choices in both arms. This measures the total effect of making the second query at inference. It does not answer what a one-query model would learn with a different training history.

## Guards

- Keep separate receipts for the intervention. Bind the checkpoint, code, mode, ordered full source, native crop, targets and fitted external readers. Require identical ordered sources and targets across views. Preserve the original scores.
- Count the real calls of the refiner and its query projection. Expect two projections per refiner invocation for intact F2 and one for the intervention, including prefix passes and the causal check. Require proof on both widths. No change to parameter values or the parent artifact.
- Require an identity wrapper to reproduce intact F2 bit for bit on a complete document at both widths. Check the one-read intervention against the native feedback switch. Assert a prefix mutation test on every capture and keep the vocabulary probability and lexical checks of the original replay.
- On identical inputs, the reported interaction must be exactly zero. Use a synthetic loss table to detect reversal of the sign and swapping of endpoints. Report failures explicitly and withhold any comparison whose controls fail.

## Measurements

Compare four prediction paths. N is the native distribution including the pointer, C the [calibrated sparse policy](../calibrated_cache/README.md), R the frozen external contextual reader and A its separately fitted alternative. Each uses its aligned width. Let D(X) be mean loss with feedback disabled minus mean loss with feedback enabled for reader X, so a positive value favors the second query. Calculate the following six document-level effects at each width.

| Effect | Interpretation |
|---|---|
| D(N) | Value of the second query in the native model |
| D(C) | Remaining value with calibrated sparse copy |
| D(R) | Remaining value with contextual corrections |
| D(A) | Remaining value with the fitted alternative |
| D(C) − D(N) | Additional gain from calibration in intact F2 relative to one-read F2 |
| D(R) − D(N) | Additional gain from contextual memory in intact F2 relative to one-read F2 |

One simultaneous family covers the 12 effects. Apply the document bootstrap, standardization, seeds and constant-effect rule of the [width study](../width_trial/DESIGN.md) independently of the width and offer families. Report point estimates, simultaneous limits, pointwise intervals and four domain effects, including negative results. Show accuracy and the 4K index crop on 16K neural inputs descriptively. Keep the external contextual search intact in both arms. Cropping only a copy index is a different intervention.

An improvement from making the second query on top of contextual memory requires D(R) at 16K to reach 0.01 nats with a positive simultaneous lower bound. Evidence for synergy additionally requires the corresponding interaction to have a positive lower bound. A large gain against native without these results does not support a refinement claim. Retain the F1 trained baseline and the separately measured compute cost whatever the outcome. Development comparisons at one seed cannot justify scaling on their own.
