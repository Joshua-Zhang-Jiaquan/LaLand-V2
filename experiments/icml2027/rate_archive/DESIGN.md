# How much of the older key must survive?

[Earlier 40-byte keys](../dot_code/README.md) · [Earlier event reader](../archive_report/README.md) · [Cost counters](BUDGET.md)

## Primary question

Using 40 bytes for each earlier event retained some information about
which event to retrieve. It lost 0.044411 nats per target relative to
full dot products with the same opportunity features. The corresponding
loss gaps for the projection and quantization were 0.023850 and
0.020561. Improving only one component could leave the overall gap
outside the 0.020 tolerance.

The primary design **M** spends 160 bytes on a key, one eighth of the
1,280 bytes required for 640 BF16 values. It includes three times as
many coordinates as the earlier C2 and gives the leading 160 more
precision. At write time it quantizes the first 160 principal coordinates
to four bits each and the next 320 to two bits each. The last 160 are
omitted. It retains a separate byte for write surprise, as does every
new path. All paths use the unchanged trained reader.

Fix the design, numerical tests, loss comparisons and decisions before
fitting these codes or computing new development results. These 64
histories influenced the design through the earlier study. All findings
are exploratory. No new task data, held-out results, promotion to
confirmation, GPU reservation or change to a training job.

## Fit and freeze

Use the [same fit sample](../dot_code/DESIGN.md) from the 192 training
prompts of frozen flat F2 step 11,778, seed 42. Take the 128 rows at
zero-based indices 63 + 126 j, j from 0 to 127 in order, from each
16,384-position pre-emission tape. All 24,576 rows precede the scored
suffix. No outcomes, reader scores, development inputs or training
validation data enter this fit.

1. Expand BF16 states to FP32, center in FP64 and use eigenvectors of
   the population covariance in descending order. Orient each so the
   first coefficient of largest magnitude is positive. Require the same
   320 leading axes and mean, stored in FP32, as the previous C1 book.
   For Raw retain the same mean and replace the basis by the identity.
   Use FP64 projection with these stored values and round the result to
   FP32 before fitting or encoding.
2. For each scalar coordinate independently sort the projected sample.
   Initialize K = 16 or 4 levels at zero-based indices
   floor((j + 1/2) n / K), j from 0 to K − 1, where n = 24,576.
   Perform exactly 16 Lloyd updates using FP64 adjacent midpoints,
   equality assigned to the lower bin and FP64 means of the sorted
   values. Retain the previous level for each empty bin. Recompute the
   midpoints and store cuts and levels in FP32.
3. Encode each coordinate in the lowest available bits of a byte, in
   order. An encoded value equal to a cut uses the lower bin. No byte
   crosses a precision boundary. For write surprise in [0,16], multiply
   by 255 / 16 in FP64, round ties to even and store one unsigned byte.
   Run the fit twice with one CPU thread. Require identical sample,
   configuration, parameters and digests. Freeze all five books before
   deriving any new development score.

## Read

Use the same 64 ordinary 16K histories and the same 256 supplied
targets per history as C2. The neural input spans only 4,096 positions
except in R16. The first 12,288 positions have already closed when
scoring starts. Compute write surprise and finish encoding before
prediction. Keep no raw earlier keys in the new read paths. The lexical
index can access the same earlier accepted IDs. Leave all recent keys,
candidate generation, mixture parameters and local opportunity features
unchanged relative to Q. Use the same local/global distinction as the
[earlier comparison](../dot_code/DESIGN.md).

For query q, mean m, retained directions u and decoded scalar levels z,
the earlier score is

```
(q · m + sum_j (q · u_j) z_j) / 640
```

For each packed byte, compute a 256-entry table containing its terms
for this query. Sum the corresponding entries in FP64 and cast the
result to FP32 after division. Do not expand the earlier key matrix
during lookup. Z uses direct projected products. The reader still
visits every earlier event. Reducing stored bytes does not establish
faster generation or linear total work over an unbounded stream.

| Path | Change |
|---|---|
| RL | Contextual reader with local semantic keys |
| RA | Aligned earlier keys with global opportunity features |
| R16 | Full 16K neural and contextual reference |
| Q | Exact earlier dot products with byte surprise and local opportunity features |
| C2 | Frozen earlier 40-byte code with 160 principal coordinates and equal-count cuts |
| M | 160 leading coordinates at four bits and the next 320 at two bits |
| D4 | 320 leading coordinates at four bits |
| D2 | All 640 principal coordinates at two bits |
| Raw | All 640 centered original coordinates at two bits |
| Z | M projection without quantization, 480 FP32 scalars |
| T | M codes rotated by 6,144 earlier positions, surprise unchanged |
| H | 80 leading coordinates at four bits and the next 160 at two bits, 80 bytes |

## Integrity checks

Authenticate all five reused paths against their parent aggregates,
per-history records, checkpoint, token order and target identities.
Require the original C2 bytes and the Q confidence values. For each
new path, compare a first-history dense reconstruction, performed only
for verification, against every earlier score with maximum absolute
error 0.000002. Verify the exact recent scores, indices and rotated
keys. The frozen reader must receive the usual write and local inputs.

For the first history, repeat edits of the supplied suffix at offsets
0, 15, 16, 31, 32, 123 and 255. Compare full predictive distributions
up to and including the prediction at each changed position. Require
identical support and discrete decisions and absolute log probability
error at most 0.00002. Repeat the panel and all edits independently.
Require matching scores, decisions, provenance and digests. Runtime
observations vary and are excluded from identity checks. Stop on
unbound input, inconsistent output or nonfinite scores.

## One decision family

Use 16 whole histories per domain and all 16,384 predictions. Estimate
the mean gain as left NLL minus right NLL. Use the [established paired
procedure](../width_trial/DESIGN.md), PCG64 seed 177313, 20,000
stratified paired samples and one simultaneous 95% family over these
fourteen rows. Include pointwise intervals, domain means, sign counts,
greedy hits, corrections and regressions. Divide retrospective group
contributions by the total number of targets. Verify intervals with
an independent reduction.

| Row | Left | Right | Question |
|---:|---|---|---|
| 1 | RL | M | Benefit from stored keys |
| 2 | M | RA | Loss relative to the aligned archive |
| 3 | M | Q | Loss relative to exact older products |
| 4 | C2 | M | Recovery from the earlier code |
| 5 | T | M | Value of correct alignment |
| 6 | M | Z | Quantization penalty |
| 7 | Z | Q | Projection penalty |
| 8 | D4 | M | Mixed precision versus fewer directions |
| 9 | D2 | M | Mixed precision versus all directions |
| 10 | Raw | M | Mixed precision versus raw scalar codes |
| 11 | H | M | Benefit of the additional bytes |
| 12 | M | R16 | Remaining difference to a longer neural input |
| 13 | H | Q | Half-budget gap |
| 14 | D2 | Raw | Effect of changing basis at two bits |

Require rows 1 and 4 to have means of at least 0.010 nats and strictly
positive simultaneous lower bounds. Require row 5 to have mean at
least 0.005 and a strictly positive lower bound. Require both rows 2
and 3 to have simultaneous upper bounds below 0.020. Use unrounded
estimates. Zero bootstrap variation cannot satisfy a check.

Only passing all five checks would qualify M for a separate efficiency
study. No alternative may replace M in this decision. A unique benefit
of its bit allocation would additionally require positive simultaneous
lower bounds for rows 8, 9 and 10. A loss advantage over C2 alone cannot
isolate precision, projection width or the fitting algorithm. Recurrence
groups do not identify causal use of distant evidence.
