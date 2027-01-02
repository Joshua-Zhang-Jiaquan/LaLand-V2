# Start local semantic search on the first accepted continuation token

[Prompt-key baseline](../sketch_local/DESIGN.md) · [Cost result](../sketch_service/README.md) · [Shared storage](../sketch_shared/README.md)

## Reason for the change

GR calls the neural reader on the last 3,840 prompt tokens a second
way to obtain all pre-emission states. That made prefill expensive on
a single CPU. GL uses a 16K lexical index with the ordinary 4K neural
path. Can the reader keep GL's prefill and still gain from semantic
search as a continuation grows?

Freeze this protocol before running any new panel predictions. All
earlier GL, GS, GF, GR and calibrated scores are known. Keep F2, both
queries, seed 42, step 11,778, its pointer and all bounded heads fixed.
Do not fit on the new inputs. No additional data. Use the same 64
familiar histories, 16 per domain. Score exactly the same 256
continuation tokens per document. Preserve the 16,128-ID prompt for
lexical search and exactly 3,840 prompt IDs for the neural path.

## One change to the available memory

Start from **zero** local keys. No local information from the prompt
is inserted into the external index. Global lexical retrieval still
covers the full committed prefix. Native scores still use the 4K
neural path. At the first prediction, use GL directly, then write
the accepted token and its original pre-emission code, indexed from
zero in the local view. The revised query is never a write key.
Perform one prediction and one write per subsequent position in that
order. Do not refresh or pad the local view with older prompt keys.
At offset j the reader can retrieve only the j earlier continuation
positions using semantic codes.

Use the [same combination rule](../sketch_local/DESIGN.md) from
offset 1. For S0, F0 and R0, add the corresponding local change to
the global lexical change, subtract the local lexical change and
clip the result to ±12. Normalize once over the union and residual.
No local occurrence statistics from the unindexed prompt are allowed.
S0 uses 64 local postings. F0 adds 32 with the original query. R0
uses the provisional S probabilities to update the address before
the extra 32 probes. The global index contributes 32 lexical postings.
The local prompt affects counts and recency as well as semantic
search in the original implementation. Its removal tests the
combined effect. F0 and R0 have different fitted heads.

## Integrity checks

- Bind all 64 original inputs, short neural traces, transforms,
  coefficients and earlier scores. Reproduce GL in full. Require
  the first prediction of each new arm to be identical to GL.
- Compare the [offline panel](batch.py) with the [one-row reader](online.py)
  in both ordinary and optimized modes on all 256 positions. Check
  issued lookups, empty slots, offsets, codes, exact IDs and features,
  adjustments, greedy decisions and target losses. The first
  composition has no local contribution. Its placeholder column
  differs from GL's 40 actual features. Check each against its own
  schema and compare all actual scores. Require exact discrete
  matches and ≤10⁻¹² absolute error for probabilities and losses.
- Replay all rows. On the first document repeat the eight existing
  [prefix interventions](../sketch_local/DESIGN.md). Compare forecasts
  through each changed ID. The older-only edit must preserve every
  purely local prediction. Retain the 10⁻¹¹ prefix tolerance.
- Freeze both complete reductions and independently reconstruct the
  contrasts. A broken binding, failed replay or prefix check blocks
  interpretation. Keep all complete cases.

## Paired language analysis

Use [the same bootstrap](../width_trial/DESIGN.md) for one family of
13 loss contrasts. Resample 16 whole histories within each of four
domains for 20,000 draws, PCG64 seed 177313. Keep the same draw for
all effects. Report the pointwise percentile intervals and joint
95% maximum absolute standardized deviation bands. Constants remain
descriptive. Report every mean and greedy count by domain. Positive
differences favor the right-hand reader.

| Order | Contrast | Interpretation |
|---|---|---|
| 1 | GL − R0 | Benefit over the global lexical reader |
| 2 | GR − R0 | Retention relative to the original GR |
| 3 | C − R0 | Difference from calibrated 16K lookup with short neural context |
| 4–7 | GL − S0, GS − S0, GL − F0, GF − F0 | One-search and fixed-query controls |
| 8–9 | S0 − F0, F0 − R0 | Extra search, then query revision with its fitted head |
| 10–11 | GL − R0 on positions 1–32 and 33–256 | First block and subsequent blocks, divided by 32 and 224 |
| 12–13 | GL − R0 on distant repeats and first occurrences | Each divided by all 256 targets per text |

Use [the full-prefix buckets](../history_profile/DESIGN.md) only after
forecasting. A distant repeat has its last occurrence strictly more
than 4,096 positions back. Group membership alone cannot demonstrate
which evidence caused the correct answer.

Advance R0 on quality only under all three conditions.

1. Rows 1 and 3 each gain at least 0.010 nats with a strictly positive
   simultaneous lower bound.
2. Row 2 has a simultaneous lower limit above −0.020 nats.
3. R0 loses no total greedy hits against GL.

Separately require row 9 to gain at least 0.002 nats with a positive
simultaneous lower limit to support the revision package. No constant
effect can clear an interval condition. Do not replace R0 on the basis
of other rows. Within this same development panel, success would warrant
further evaluation. It cannot establish out-of-sample gains, a causal
effect of feedback alone or reliable retrieval at longer windows.

## Service measurement

The numerical study can proceed without service measurements.
[The service plan](SERVICE.md) uses fresh serial requests and the
same cost ceiling as the earlier study. It requires a successful
replay and integrity audit irrespective of quality. Report the quality
and cost outcomes separately. Count 256 live projections over a
256-token continuation, plus the memory of the combined reader. An
offline computation also builds independent indexes and retains all
predictions for audit. Those arrays do not establish online speed,
peak application memory or GPU performance.
