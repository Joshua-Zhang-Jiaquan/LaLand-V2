# A second address read with a fixed amount of memory

## Question

Can feedback choose better distant evidence than a second search with the same original query? Compare both to a single search and a bounded lexical reader at equal model size. The previous full external reader at 16K is a quality reference. Its support cap only limits the last stage. We want to limit the earlier search as well.

Freeze this protocol before fitting and before applying the new reader to any development trace. The calibrated reader, the original full-context result, preliminary four-way training scores and the first query-count checks are known. Treat the outcome as method development on familiar sources. The reference uses the same weights and accepted targets. Its fitted scores are not an additional training set. Do not use the experimental answers to tune or refit.

## Model and data

Freeze flat F2 at 10 billion positions, step 11,778, seed 42. Use its native full 16,384-position view with the trained pointer. For this first estimate keep the native second query on in every arm. The two address searches below happen after the neural state has been computed. They answer a different question from disabling a [neural query](../refinement_trial/DESIGN.md).

Use the 240-row ordinary training block with SHA-256 `c40cdcb5c68ea16a5e937cff71474252b2d09bce843aa3fffea035f9034622ef` over little-endian uint32 values. Fit on the first 192 rows and use the final 48 as training validation. Use the last 256 predictions of each row. No rows or labels from another split can influence the centering, fit, optimizer, candidate generation or feedback choice. Exclude a run if the full-row or suffix fingerprints of a fitting or validation row match a development row.

After the fit is fixed, score exactly the [64 development texts](../context_trial/DESIGN.md) in the registered order. The evaluation uses 16,384 next-token targets, including all events where the reader has no useful offer. Raw IDs, document outcomes, fitted weights and private traces stay outside the repository. Check each frozen input, retrievable source and target identity and preserve independent checksums.

## Address space and search budget

Use a [fixed allocation](../sketch_index/README.md) per sequence. At prediction t only committed positions strictly below t are eligible. Keys come from the causal decoder state immediately **before** its corresponding observed token. Store the resulting code and ID only after accepting that token. A read never appends a prediction. Even during replay a position must not be addressed by its own target.

Compute a 64-dimensional Rademacher projection of the 640-dimensional decoder state. Use a fixed PCG64 matrix with seed 815011. Estimate a mean and RMS deviation for each projected dimension using only prompt positions in the 192 fitting histories. Subtract the mean, divide by the positive scale and clip at four standard deviations. The sign gives a 64-bit key, little-endian within the code. Hold the 64 real coordinates of the current query only. Keep the same code for insertion under every policy.

1. Lexical addresses come from four suffix lengths (1, 2, 4 and 8), each with 32,768 buckets of eight recent positions. Filter actual token matches to reject collisions. Examine at most 32 postings.
2. The first semantic search takes 12-bit slices starting at bits 0, 16, 32 and 48. Each table holds 4,096 buckets of eight addresses. It adds at most 32 postings.
3. A second search takes 12-bit slices starting at bits 8, 24, 40 and 56, wrapping around bit 63. Use the same four tables in both second-pass arms. Examine at most another 32 postings.
4. Deduplicate positions and word IDs. Always include the top 15 native predictions, reserving the 16th unchanged so an unlisted winner can be identified exactly under the supplied ranking. Discard postings of this reserved word. Force the recorded native winner to lead exact native ties. At most 111 IDs receive corrections. For repeated words use the maximum exact suffix length up to 16 and contextual agreement, distance, count and channel features. Count a position once even if it came from several channels.

Bound storage at 13,518,920 native index bytes at capacity 524,288, plus fixed model, projection and request workspaces. At shorter widths also report the allocation for that actual width. Never count an offline saved decoder matrix as a serving implementation. Measure query projection, index prefill, two passes, ranking and corrections as well as the index alone. Include vocabulary top selection in cost limitations. A 16K timing cannot establish scaling or behavior at larger lengths.

## Fixed read policies

| Code | Source | Question |
|---|---|---|
| L | Exact suffix postings only, no contextual similarities | What can lexical features and native scores explain? |
| S | Lexical and first semantic postings | What does the first contextual read add? |
| F | S and second semantic postings at the original code | Is another set of candidates sufficient? |
| R | S and second semantic postings at the feedback code | Does updating the address help? |

S first scores the listed words. For each supported word choose its representative past position by longest matching suffix, then most agreeing bits, then most recent. Average the representative sign vectors with their listed S probabilities as weights. Leave probability on all unsupported words out of the sum, without renormalizing. The feedback code is the sign of the real projected query plus 0.75 times this weighted sum. No supported mass means an unchanged query. F also computes S. Both F and R use the same feature dimension, fixed total search budget, original query similarities and independent final fits. Only the second address differs. As a check, feeding the original code into both search paths at the same parameters must produce identical outputs.

Use the [normalized sparse correction](../sketch_law/README.md) over the native vocabulary. Cap adjustments smoothly at 12 log units in either direction. Keep residual native odds intact. Fit with zero initialization and single-threaded L-BFGS-B. Use an L2 penalty of 0.0001 on the mean per-position loss, including the intercept, and the same feature scaling across arms. If a finite iteration limit is reached, continue that optimizer with a higher limit at unchanged settings or report nonconvergence. No hyperparameter selection on the 64 texts.

To generate R's second addresses for fitting without using the current labels, fit S on odd rows to generate even fitting rows and conversely. Use S fitted on all 192 for the separate 48-row training validation and for the fixed development evaluation. Fit L, S, F and R on all 192 rows. Record every arm on all 48 validation rows. Keep all four comparisons regardless of rank. Freeze a digest of the fitted parameters, code and training-validation summaries before scoring development.

## Checks and decision

Check prefix invariance under changes at and after a prediction, posting bounds, duplicate removal and chronological order, exact native normalization, detached prediction before observation and target-independent representation. Compare likelihood and gradients with a small enumerated vocabulary. Record any probability repair and score rounding. Report both greedy hits and regressions. Distinguish measurements of repeated, reserved and unsupported words as descriptive.

Use paired document means for the registered loss contrasts below. Positive gains favor the second reader. Compute one simultaneous 95% family with 20,000 stratified paired draws and the [same procedure](../width_trial/DESIGN.md) as the crossed-width study. Include four domain means and pointwise intervals. Record the full set even if an early contrast fails.

- Native minus R and calibrated copy minus R.
- L minus S, S minus F and S minus R.
- F minus R. This is the primary test of address feedback.
- R minus the full external contextual reader. This measures the price in loss of bounded search.

Require a positive simultaneous lower bound on F minus R and at least 0.002 nats per target to support the extra feedback. Require a positive lower bound on calibrated minus R and at least 0.01 nats to call R useful against calibrated copy. An upper bound below 0.05 on R minus the full contextual reader supports approximate quality retention on this panel. No training, timing, precision-at-distance or architecture claim follows from a loss comparison alone. Any revised configuration needs its own subsequent record.
