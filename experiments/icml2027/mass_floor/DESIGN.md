# Can the reader use the agreement between its two history lengths?

The [previous experiment](../interval_copy/TABLES.md) protected every contiguous span against excess loss over a reference predictor. Only 70 of 18,432 predictions admitted a remote vote. With the votes unchanged the unclipped posterior had better mean loss. Earlier full-history voting used more matches but made costly errors on some spans. Here the reader keeps all those matches and uses information already available in the sparse distribution to set a safe mixture weight.

## Conditional distribution and bound

Use one neural next-token distribution P and one [four-posting lookup](../suffix_cache/index.py). Construct the original [online posterior](../suffix_cache/engine.py) separately for the near and the full index with its original prior, updates and 16-token match limit. Call the resulting predictions B and F. Cropping the postings before forming B leaves the same result as a separate shorter lookup. No remote match is required. Both posteriors update independently after observing each token.

Each distribution is a convex combination of P and point masses on at most four observed successor IDs. On the union of these components, add duplicate votes first and write the weights as b and f. Include P once. Compute

    d = max over i with b_i > 0 of max(0, 1 − f_i / b_i).

For every ID y, F(y) ≥ (1 − d) B(y). This certificate uses only sparse coefficients. It remains valid if several components put mass on the same ID. It is conservative when the neural probability also covers an ID in the sparse support.

Initialize the remaining loss allowance s = C = log(2)/4. At every prediction let h = 1 − exp(−s). If d = 0 take α = 1. Otherwise use α = min(1, h / (2 d)). Predict M = (1 − α) B + α F, then observe the accepted token y and update

    s ← min(C, s + log(M(y) / B(y))).

No restart within a recipient and no moving threshold. Use double precision, log-space calculations for the posterior masses and stable arithmetic near zero. For the fixed 256-target episodes check the maximum excess up to 10⁻⁹ nats.

The floor M(y) ≥ (1 − h/2) B(y) ≥ exp(−s) B(y) implies the updated s is nonnegative. The one-step excess log(B(y) / M(y)) is at most the old s minus its new value. Summing on **any** interval gives at most C. The factor of two retains some future allowance after even the worst possible single token. This proof is conditional on a common continuing history and positive base probabilities. Crossing an independent reset can use another allowance. It does not bound decoded sequence error or absolute NLL.

## Controls using the same two distributions

- Use B alone and F alone.
- Use the previous [uncapped full policy](../guard_replay/README.md) starting from logits corresponding to full weight 1 − exp(−C), updating by the likelihood ratio of F to B.
- **Cap alone** uses α = h with the same update of s. This caps the posterior of the preceding policy without inspecting component overlap.
- **Half allowance** uses α = h / 2 under the same update. This is the proposal with d replaced by its trivial upper bound one. Both cap controls have their own s and must meet the same interval bound.

The single proposed path has two child log odds and one allowance scalar. Updating the shared distribution should require no extra network inference or vocabulary projection. Test an independent probability-space calculation, normalized mixed distributions, unseen-token isolation, stability under extreme losses, and equivalence of greedy sparse choice and a dense reference. No speed claim from source inspection.

## Scope and fixed decision

The **primary** test uses only the [existing constructed development panel](../short_reader_262/DESIGN.md) with 40 recipients and 256 targets each. Wait for F2 at 11,650, both required development checks, verified digest and the original short-reader replay. Fix the 4,096-position neural inputs from that capture and the near sparse index to the same 4,096 positions. Use all 262,144 positions in the full index. The far interventions exchange the first 130,816 positions with a same-language partner or remove them, in both cases leaving B and neural predictions unchanged. Every exchanged position precedes its first scored target by at least 131,073 positions. Include the original 262K neural version separately. Reconstruct the published parent. No new neural run on measured data.

Keep the same paired rows, ten English and ten Chinese reciprocal pairs and 10,000 shared PCG64 draws within language at seed 42. Positive contrasts favor the proposed policy. Require positive lower limits of a **simultaneous** 95% band across all five primary differences for a joint finding. Use the 95th percentile of the maximum absolute centered error on these five paired NLL contrasts. A lower limit of zero fails.

1. B minus M.
2. Half allowance minus M.
3. Cap alone minus M.
4. M with only the final 131,328 index entries minus M.
5. M with exchanged distant history minus M.

Items 2 and 3 test the benefit of component matching over the two cap controls. Require both 4 and 5 before attributing any of this panel's gain to history beyond 131K. Disclose the uncapped alternative and F even if one has better mean loss. Include aggregate likelihood, signs with 10⁻¹² tolerance, domain means, worst span excess and the number of recipients over the quarter-bit limit. Results from a 4K neural model with a long sparse index do not establish an equally long useful neural window.

The **descriptive** comparison repeats all policies on the earlier 131K training histories from [interval copy](../interval_copy/DESIGN.md). Match the same near index starting after 65,280 positions. Keep both original neural lengths and both pre-exposure snapshots. Use the same 36 whole-pair draws, stratified with three English and 33 math pairs. Since the near history is also the shortened index, that intervention is B. Check the previously registered full-policy scores and compare with the eight-token filter. No new decisions from the 131K data.

Only seed 42. Never combine strata or checkpoints across the two panels. The training panel is already well studied. The development histories may concatenate unrelated sources. Neither comparison qualifies a candidate or replaces an existing gate. No confirmation, test access or standalone 524K run.
