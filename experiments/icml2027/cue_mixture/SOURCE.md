# Does the intermediate cue fail because the first record wins?

Keep this mechanism probe separate from the Bayesian comparison in the [design](DESIGN.md). At the F2 checkpoint after 2,048 updates the full intermediate cue lowered linked two-hop teacher-forced loss to about 2.61 from 4.58 nats, yet it returned just one complete four-token reply in 128 attempts. At update 4,096, on the different revision task, F2 frequently chose whichever retrieved record came first. These results motivate the following post hoc development experiment. Repeat at F1 at step 2,048 for sensitivity.

## Fixed hypotheses and operations

Use only the pre-existing adaptive-unigram lookup and relay trigger. No gold address, current target, alternate wording, bridge length label, answer length or task type enters generation. Preserve the decoder features, both K/V pages, trained alignment, order, vocabulary distribution and total copy probability under the intermediate cue, conditional on the same visible history. The first and second slots are the two pages returned by the lookup in their actual order. They have no guaranteed roles.

Cross two factors in the **conditional pointer distribution**, keeping the original intermediate gate even when modifying pointer scores.

| Condition | Possible source positions | Reader bias in the pointer |
|---|---|---|
| intermediate | Both pages | Retained |
| second | Second page | Retained |
| unbiased | Both pages | Subtracted |
| unbiased_second | Second page | Subtracted |

For each variant, apply the mask and subtraction before renormalizing the 32 pointer probabilities. Remove only the additive evidence bias from the refiner. The embedding, decoder query, content attention and source embeddings may still be biased. No weights change. No position in the first page is deleted from the encoder, sparse memory or decoder context. Commit only the clean text between questions. At ineligible prefixes keep the trained prediction unchanged everywhere. Compute both first and complete accuracy and causal loss on all related questions, reusing the same stratified paired bootstrap as the Bayesian comparison. Report the first-step pointer mass on each page, how often it favors page one, and which page contains the emitted first token. Count tokens in both pages or neither separately. Keep any gains on this development construction separate from general language quality.

A gain from restricting the source diagnoses competition between pages. A gain from removing the explicit bias implicates one component of that competition. These are interventions on a trained readout. Neither establishes the correct training objective. In particular, a lookup rule that always prefers the second record after a match can still be wrong when the two pages carry partial, contradictory, duplicated or unrelated information. No routing or scaling decision follows from this probe alone.
