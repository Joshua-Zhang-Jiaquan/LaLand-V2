# Does the short neural reader stay within a serial cost budget?

[Paired neural query check](../query_latency/README.md) · [Shared index](../sketch_shared/README.md) · [Quality study](../sketch_local/DESIGN.md) · [Study-wide cost target](../../../PLAN.md)

This supplementary CPU experiment freezes the request paths, audit and
analysis before fitting the four bounded heads. The earlier calibrated
clocks and single-query results are known. The primary 64-history language
study and the address controls govern any claims about accuracy. No source,
head or interval here may replace those studies.

## What is measured

Use the flat F2 with two internal queries, trained pointer, 10 billion
positions, seed 42, step 11,778. Keep one shared, authenticated weight
replica with its original autocast settings. Use one numerical CPU thread
and batch size one. Start each request from scratch. All paths start their
neural computation at the last 3,840 tokens of a 16,128-ID prompt. Accept
the first **33** of the 256 supplied continuation IDs. This opens two
blocks, makes one clean commit at token 32 and releases the incomplete
second block without flushing it.

| Path | Additional inputs and charged work | Index payload in bytes |
|---|---|---:|
| N4 | Native neural and aligned pointer | 0 |
| C16 | All prompt IDs for calibrated lexical lookup | 262,144 |
| GL | All IDs for learned lexical lookup, native entropy and leading IDs | 6,244,416 |
| GR | GL plus a 4K semantic suffix, feedback, local lexical subtraction and composition | 7,333,976 |

N4, C16 and GL use the ordinary commit-only neural prefill. GR must
produce its 3,840 pre-emission states. Charge one full clean causal
prepare and denoise over 120 blocks, including the additional two
internal query projection calls, before installing the carry. Capture
each subsequent active state inside the ordinary emission. Do not decode
an answer twice. GL and GR form the complete serial native score vector,
including a full-vocabulary normalization check, entropy and top 16. A
reusable ID map is outside the per-request time. Include the observation,
binding checks, every acceptance, release and request-level allocations.
Report array and weight costs separately from index payloads.

## Frozen sources and order

Wait for the replayed training-validation freeze, the primary 16K quality
result and the check of the shared-index implementation on all 64 familiar
histories. Use only the first 16 of those shifted histories with the same
accepted suffixes and arm-specific recalculation. No neural inputs are
read from a precomputed trace inside a timed request. Do not use the other
172 examples or any sealed data. The [independent prior clocks](../query_latency/TABLES.md)
came from a different input selection.

A group has all four paths for one document. For each slot s from 0
through 3, visit domains d in order (j + 2s) mod 4 for j from 0 through 3.
The development row is 4s + d. Within the group use path indices
(d + s + k) mod 4 with k in order 0, 1, 3, 2 and the table order above.
Each path occupies every execution position within every domain. Record
cumulative process CPU and wall nanoseconds through prefill, acceptances
1, 8, 32, 33 and release. A single forced collection before each timed
request, compilation, one-time weights, private storage and independent
controls are outside the interval. Exclude no slow complete case.

## Unmeasured controls and recovery

Require the ordinary and instrumented neural paths to agree byte for
byte on raw emissions in an untimed control. Verify the calibrated
decisions with direct prefix scans and losses with the decimal reference.
Compare the trained readers against fresh batch computations on the
resulting **serial** score columns. The batch routine expects 256 rows.
Extend only its unused suffix with the last observed ID, state and native
distribution. It receives no later text. Require exact agreement on
candidates, features, greedy choices and hit counts, and at most 10⁻¹²
absolute error for the compared probabilities, corrections and losses.
Allow 10⁻¹⁰ nats for the calibrated decimal reference. A discrepancy
blocks the corresponding comparison. This experiment cannot establish
identity between serial and parallel neural runs.

Store one complete audited group per private receipt. Authenticate all
completed groups and the active bindings before resuming. Recreate
incomplete groups in full. Record interruptions and each preparation
that produced a complete group. Replay the receipts and reductions without
rerunning clocks. Publish only aggregates and digests.

## Decisions

Use a median of paired within-document ratios, GR divided by each of
N4 and C16, through eight accepted tokens and through release. Keep
the four process-CPU comparisons together. Use the same 10,000 paired
whole-document resamples within domains, four per domain, PCG64 seed 42
and linear quantiles. Require an upper endpoint at most 1.30 on **each**
two-sided 98.75% interval and at least 12 of 16 ratios at or below 1.30
at **each** cut. The four limits are a Bonferroni screen at 95% family
coverage. This is a local feasibility check using the project cost ratio.

Report control minus GR losses and accuracy differences and all other
ratios with descriptive 95% intervals. Include both clocks and per-path
median and 95th percentile times. An unsuccessful or unresolved result
must remain visible. This short forced-continuation study cannot establish
GPU serving cost, free generation, a change to the trained network,
generalization or context use beyond 16K.
