# Contextual correction improves F2 predictions on familiar text

[Results](TABLES.md) · [Analysis plan](DESIGN.md) · [Paired estimator](../context_inference/README.md) · [Machine-readable aggregate](result.json)

**The complete contextual reader reduced loss on all 64 texts against calibrated copy.** It scored 2.640240 nats per target against 3.040960. The mean gain was 0.400720 [0.354115, 0.449251]. Greedy accuracy rose from 46.014% to 50.366%, including 1,254 corrections and 541 regressions. The four mean gains range from 0.322485 nats in English to 0.483923 in QA.

This establishes the quality of a complete reader on a reused 16K development sample. There are three important limits.

1. **The address rule remains unresolved.** The alternative with separate write and read confidences scored 2.642820. The difference of 0.002580 nats [−0.001963, 0.007158] misses the 0.01 criterion. The contextual reader corrected 236 of its mistakes and broke 228 correct predictions. Its net advantage was eight next tokens out of 16,384.
2. **The search remains expensive.** The contextual implementation keeps the decoder states of the prefix and compares against earlier positions. Capping the final word shortlist at 62 does not cap this search. Neither the latency of the proposed method on H100 nor its feasibility at long lengths follows from this experiment.
3. **The gain has several possible sources.** A gain may come from better estimates of repeated words, corrections to the relative odds of seen and unseen words, or language-specific priors. The [width study](../width_trial/DESIGN.md) varies the history and the [fixed-weight intervention](../refinement_trial/DESIGN.md) varies the number of neural queries. Both are needed for attribution.

## What the controls share

Flat F2 trained for 10B positions with seed 42. We use its final checkpoint at step 11,778. Every method uses the same native scores and trained pointer. The two full contextual candidates share their 62 listed IDs, prefix states, opportunity features, context information and residual groups for other seen and unseen words. Their confidence features, coefficient counts and fitted weights differ. The contextual head has 4,139 coefficients and a final 154-coefficient correction. Its closest alternative has 1,983 and 148. This comparison cannot isolate the value of any one feature or the use of a second neural query.

The separate [calibrated copy rule](../context_copy/README.md) updates its fractions from completed predictions. It uses no labels from the current position to choose its forecast. Keeping the trained pointer matters because the new reader competes against a native model that can already reuse a prior token.

### Population and interpretation

The development histories start 768 tokens away from the common stage comparison. Each domain supplies the first 16 of 59 eligible histories in the original ordering, interleaved across English, Chinese, math and QA. Each history includes 16,128 prompt IDs followed by 256 targets in order. The training and selection block has 192 fitting and 48 validation histories. The development panel has been seen during method development. Its results remain exploratory. Do not subtract them from those on the [unshifted sample](../single_calibration/TABLES.md).

Each reader is evaluated under the correct preceding tokens. Accuracy describes greedy next-token prediction here. It does not estimate complete generations. We used 20,000 within-domain paired bootstrap samples for pointwise intervals and 100,000 paired sign draws per contrast. There are separate Holm corrections for the seven loss and seven accuracy comparisons. The whole document is the paired unit.

## Cost and causality

The 16,384 × 640 stored BF16 state array uses 20 MiB per document before vocabulary traces, projections or other workspaces. The committed history ranges from 16,128 to 16,383 possible positions. A full comparison to each eligible position would examine 4,161,408 pairs across the suffix. The offline vectorized implementation can form square or rectangular tiles that also contain masked entries. The eligible pair count is distinct from the actual operations. Per-row candidate scores, priors and earlier opportunity corrections must exclude future entries before exposure to the reader. The stored trace includes a future dictionary for identification only. A column must have been available at the prediction to influence a prior-word score.

The [timings](TABLES.md#offline-work-per-document) cover all 64 CPU records without removing warm-up. Native capture includes features and persistence. The 25-reader suite includes its shared preparation and multiple control paths. The single-copy timings start from the stored native trace. Their median process CPU times are 0.041 s for the full calibrated lookup and 0.028 s for its cropped variant. These are offline components. End-to-end requests need separate timings and must include state creation, search, vocabulary scoring, normalization and commits.

The native score for the target is stored at higher precision than the FP32 log probabilities for prior words. The calibrated check bounds rounding using the neighboring representable numbers and the exact native maximum. The deterministic choice takes the lower ID among adjusted ties, keeping the recorded native maximum as the unboosted candidate. Thirteen full-width forecasts have overlapping rounding intervals, too few to account for the 713 additional correct predictions. For the external reader, the first maximum in encounter order wins within the seen group. Its implementation favors the unseen group at equal group maxima, using the lowest winning ID among adjusted unseen groups. The likelihood results are independent of these greedy tie breaks.

## Replay and provenance

The verification regenerated the CPU captures from frozen F2 and checked the accepted suffixes, native predictions, stored identities and prefix controls. It then reproduced the archived aggregate for all 25 methods, including the original six-control comparisons, before accepting a seventh control. Two reductions of the new scored records gave identical bytes. The [protocol](DESIGN.md) records the original checkpoint, external choice, source, fitting split and archive identities. The external implementation was available as a content-pinned snapshot without an associated Git revision. The aggregate records its measurement and input pins. Per-document traces, private training inputs and weights stay outside this repository.

To regenerate the table and check its domain arithmetic, corrections, decision thresholds, adjusted p values, timing bounds and artifact identity, run from the experiment directory.

```bash
python -BS -m context_trial.report context_trial/result.json | cmp - context_trial/TABLES.md
python -BS -m unittest discover -s context_trial/tests -v
```

A full paired replay also requires the frozen private inputs. Use [context_inference](../context_inference/README.md) on the aligned loss and top-one arrays with the original archive bytes. The public aggregate cannot reconstruct the document resamples or authenticate a new checkpoint.

Aggregate SHA-256 `b0af748d8fc1810f57c0b4226846b5a7bcc7c033a35962b986200dfa7703d55e`
