# Is the learned readout needed for a linked answer?

On the existing 128 development questions at step 2,048 the F2 mixture with a direct pointer hypothesis reproduced 113 complete four-token payloads. The intervention activated exactly 113 times. The prompts have a regular layout, making it important to test whether a parameter-free reader matches this result.

## Two controls fixed after the linked result

Use the same adaptive unigram reader, query and two historical addresses. The algorithm never receives an answer, position label, natural language prompt marker, key or bridge length, required-page annotation, task or trial identifier. It sees only the visible prefix. Reproduce the admitted intermediate cue using the existing policy. Independently check it by enumerating exact prefix matches and by computing the route again from a prefix cut.

* Continuation control. If the cue was admitted, locate its unique matching run on the second selected page under the original one-following-position rule. Emit at most the next four tokens **on that page**. Include every short, vetoed and incomplete case in the denominator. Do not continue onto a new page. Short emissions can receive first-token credit but count as full-answer failures.
* Layout control. Read positions eight through eleven of the second selected page, zero based. This shortcut deliberately encodes the development template. Run it without a cue veto and with the same veto as above. Do not infer an advantage from a win against this control on a different layout alone.

Neither method falls back to neural generation. Charge a veto as no prediction and keep abstention counts. These are mechanical controls for exactness on four-token reads. They have no finite vocabulary loss or probabilistic calibration claim. Report successful multi-record access separately from the predictive scores.

## Evaluation

Audit all 512 linked questions for eligibility. Score the 128 two-hop cases with complete denominators, reporting each language and paired differences against F2 commitment on the existing eight documents. Separately run the frozen 240 transfer cases with all 128 main outcomes and the 64 paired swap outcomes. Give results for gap, broken, ambiguous, crowd-early and crowd-late interventions. On the negative conditions report completion of named decoys and abstention only. Use paired resampling of 32 families within eight strata for 10,000 draws, seed 42. This control was designed after the linked result. The transfer generator and outcomes from the earlier intermediate readout were already known.

Use the same two controls on all 1,888 ordinary blocks. Count full and initial matches, activations, complete output coverage and accidental wrong completions. This is a structural diagnostic on reused public-development splits. A gain on these fixed forms cannot establish better language modeling, reasoning, long-range robustness or lower serving cost.
