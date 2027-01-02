# Can an earlier passage predict words outside the phrase matches?

[Adaptive reference](../vote_state/README.md) · [Earlier regional test](../region_trust/README.md)

Updating trust in regions gave little additional information beyond
the existing phrase matches. This test lets older material propose
additional words. It asks whether an earlier **association** between
a set of words and the words that followed it improves the next-token
distribution. The most recent 16 tokens never enter this additional
lookup. Matching a set of token IDs is lexical retrieval. Even a
successful result would not show that the model solved a reasoning task.

## Reused development evidence

Use the two authenticated panels, adjacent reciprocal partner order,
model and final 256 supplied targets from the regional study. Each
history uses original F2 at step 11,778 with seed 42 and a fixed 4K
neural window. The last 256 pre-emission distributions, true tokens,
recent crop and recipient stay fixed across all arms.

| Histories | Length | Opening | Blocks | Recent baseline length | Minimum distance to opening |
|---|---:|---:|---:|---:|---:|
| 240 ordinary | 16,384 | 12,288 | 48 | 4,096 | 3,841 |
| 40 packed | 524,288 | 258,048 | 1,008 | 266,240 | 265,985 |

Reproduce the previous calibrated and adaptive results byte for byte.
No new model inference, sample selection, training, fitting or tuning.
The packed panel concatenates texts. Prior exposure and repeated use
of both panels limit any inference. The procedure is confined to
development. It cannot open the separate long-context evaluation.

## Bounded passage lookup

Partition the opening into blocks of 256 tokens in chronological
order. A block key is the set of IDs in its first 128 positions.
Its value is the normalized histogram of all 128 tokens in its
second half, including repetitions. For word w store the number
d(w) of keys containing it and the four most recent such block IDs.
Only opening positions can enter this index.

Before predicting position t, take the distinct IDs in the half-open
interval [t − 144, t − 16). For each such w with d(w) positive,
add floor(2²⁰ / d(w)) to the score of each of its retained blocks.
These fixed integer weights avoid ambiguous floating point ties.
Rank positive scores by descending score, breaking ties in favor of
more recent blocks. Retrieve up to four. Combine the values in
proportion to the scores to obtain a distribution H. Sum integer
numerators for each word before normalizing. An empty lookup gives
no new information.

The forward index uses five unsigned 16-bit entries per ID and 128
unsigned 32-bit values per block. Its retained arrays occupy
2,505,276 bytes on the ordinary inputs and 2,996,796 bytes on the
packed inputs per index. Temporary space, Python objects and the
parent reader are extra. Construction is linear in the opening plus
the vocabulary. Each prediction takes at most 512 block increments
and 512 value-token reads. This bound applies to the new production
lookup, excluding controls and verification. No runtime advantage
is assumed.

## A causal mixture with a loss bound

Keep the earlier adaptive forecast P available with its original
updates. Each additional reader combines four experts

```
Q(r) = (1 − r) P + r H,     r in {0, 1/128, 1/32, 1/8}.
```

Give each expert prior mass 1/4 at the beginning of each suffix.
Use the posterior mean of r to predict. After the accepted token
arrives, multiply the old weights by its four likelihoods and
normalize. Empty retrieval uses P for every expert and leaves the
weights unchanged. Otherwise a word absent from H receives zero
histogram probability. Treat those two cases separately. Every arm
has its own posterior and P's state is independent of the new read.

The mixture likelihood of every prefix equals the arithmetic mean
of the four expert likelihood products, including the product under
P. Its excess accumulated loss relative to P is at most log(4), or
0.005416 nats per token over 256 predictions. This deterministic
bound also holds if H depends on past accepted words. It provides
no lower bound on improvement.

| Reader | Base | Passage values |
|---|---|---|
| read | Intact adaptive P | Retrieved histograms weighted by block score |
| safe | Intact adaptive P | None |
| rotate | Intact adaptive P | Shift each selected value by half the number of blocks, wrapping within the opening |
| donor | Intact adaptive P | Rerun lookup on the reciprocal partner's opening with the original query |
| recent | Earlier calibrated crop | None |
| exchange | Earlier adaptive forecast with the exchanged opening | Use the same histogram as donor |
| native | Original F2 | None |
| flat | Intact adaptive P | Equal weights on the same selected blocks |

Rotation preserves candidate addresses, the multiset of available
value halves and the work of each selected read. It breaks the local
key-to-value association. Donor isolates the effect of changing just
the new opening. Exchange also changes the underlying phrase matches.
Keep every distribution normalized before inspecting the outcome.
Report losses only. The available native target probabilities suffice
for this metric without scoring the full vocabulary again.

## Outcome and stopping rule

Use mean negative log probability in nats. For each panel compute
seven paired gains as comparator loss minus read loss. Reduce adjacent
recipients to reciprocal pairs. Use the earlier 10,000 seed-42
stratified draws with 30 pairs per ordinary domain and 10 pairs per
packed domain. Check frequency and direct-index reductions. Use the
97.5th percentile of the largest absolute standardized bootstrap
deviation within each panel. The two-panel Bonferroni allocation
targets 95% joint coverage for these fourteen effects only.

A robust gain requires a nonconstant comparison, a strictly positive
simultaneous lower limit and a positive mean after removing up to
three most favorable positive pairs separately for that comparison.

- **Association** requires robust gains over safe, rotate and donor
  with a mean gain of at least 0.002 nats over safe.
- **Distance** requires robust gains over recent and exchange.
- **Advance** within a panel requires both criteria. Evidence of
  utility beyond 262,144 requires the packed panel to pass.
- **Weighting** requires a robust gain over flat. This is diagnostic.

Publish the signed gains, intervals, pair counts and domain means.
Report separately the contributions of targets with and without an
existing positive sparse increment under safe. Divide by all targets
so the parts sum to the gain over safe. This partition is descriptive.
It never controls a decision.

Verify every retrieved block, score and probability against an
independent implementation. Check every cumulative mixture against
likelihood products within 10⁻⁹ nats and check the prefix regret
bound. Reproduce each complete panel and aggregate twice. Missing
or divergent predictions, incorrect causal alignment or a broken
parent replay invalidate the comparison.
