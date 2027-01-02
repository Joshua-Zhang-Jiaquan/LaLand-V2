# LaLand-V2 development results

[Fourth cycle](cycle-four/README.md) · [Third cycle](cycle-three/README.md) · [Second cycle](cycle-two/README.md) · [First cycle](iterative/README.md) · [Historical finalist comparison](finalists/README.md)

## Latest development evidence

[The next storage comparison](../../experiments/icml2027/rate_archive/DESIGN.md) holds the reader fixed and gives earlier keys 160 bytes each. It tests whether preserving more directions and spending more bits on the leading ones can recover the loss of the 40-byte archive.

[Prefix-based stopping](../../experiments/icml2027/passage_trust/README.md) skipped 39% of passage lookups at 16K and 63% at 524K. Neither panel passed the quality checks. At 524K the intact forecast still won on 19 of 20 pairs.

[Matched passage controls](../../experiments/icml2027/passage_overlap/README.md) found only 6 of 64 histories improved when adding passage retrieval to the local contextual reader. With archived keys, average loss increased by 0.00351 nats. Leave this addition off.

[Passage selection versus word counts](../../experiments/icml2027/passage_overlap/README.md) fixes 17 comparisons across three increasingly strong readers on a common 64-history panel.

[Prefix-based stopping](../../experiments/icml2027/passage_trust/README.md) preserves the adaptive reader's sparse increments and bounds the extra loss on each 256-token suffix. The design fixes twelve paired comparisons per panel before scoring.

[Prompt agreement on fixed lexical candidates](../../experiments/icml2027/lexical_residual/README.md) gained 0.00398 nats over GL, below the 0.010 target. Lexical variables alone performed better. Timing and promotion stay closed.

[Earlier passage retrieval](../../experiments/icml2027/passage_read/README.md) lowered loss by 0.01088 nats over the adaptive reader on 120 ordinary 16K pairs. All 20 packed 524K pairs favored leaving it off. These are reused development histories.

[Two-bit event addresses](../../experiments/icml2027/dot_code/README.md) retained some useful information on 64 familiar histories. They lost 0.04441 nats to exact dot products and missed both retention checks.

The [lexical scoring study](../../experiments/icml2027/lexical_residual/DESIGN.md)
keeps the candidate list fixed to test what agreement with prompt
keys adds to word ranking. The three corrections have equal capacity.
All use the same native predictions and postings.

The [passage reader protocol](../../experiments/icml2027/passage_read/DESIGN.md)
asks whether older passages can suggest words missing from precise
phrase matches. Its tests separately change the stored values, the
opening searched for them and the opening used for the base forecast.

[Prompt keys predicted from token IDs](../../experiments/icml2027/prompt_codes/README.md)
lost 183 correct predictions to lexical lookup on the same 16,384
targets. Earlier tokens helped address prediction. Revising the
address did not establish a gain. Skip the timing trial.

[Remembering signed prediction errors](../../experiments/icml2027/signed_error/README.md)
helped on the reused suffixes. The vector tied the scalar correction
at 7,872 correct predictions and missed its gain criterion. Keep
the scalar comparison and skip timing the larger memory.

[Regional updates](../../experiments/icml2027/region_trust/README.md)
preserved the ordinary 16K opening benefit against cropping and
exchange. Neither comparison was reliable on packed 524K histories.
Weighting contiguous regions failed the location criterion on
both panels.

A [cheaper way to prepare the prompt](../../experiments/icml2027/prompt_codes/DESIGN.md)
will test whether three tables indexed by earlier tokens can replace
3,840 neural keys. The trained scoring heads stay fixed. The study
preserves the word counts lost by starting from empty memory.

The [signed error experiment](../../experiments/icml2027/signed_error/DESIGN.md)
fixes a comparison between storing the errors for a word and storing
the contexts in which those errors occurred. The comparison reuses the
same development histories. It has no result yet.

[Updating the inverse](../../experiments/icml2027/ridge_inverse_cost/README.md)
saved 21.46% of CPU time through scoring for the corrected read
against a direct solve on prepared inputs. All 64 histories favored
the inverse. The simpler version was faster still. These savings
apply only to this part of the reader.

[The next CPU measurement](../../experiments/icml2027/ridge_inverse_cost/DESIGN.md)
pairs both inverse readers, two iterations and a direct solve on all
64 histories. The primary test charges every prompt build and the
common readout. No measured speedup follows from the algorithm alone.

[The streaming inverse](../../experiments/icml2027/ridge_inverse/README.md)
retained 7,860 correct predictions with and without a correction.
Correcting the direction matched the direct solver’s loss within
0.00000013 nats but slightly increased loss relative to the simpler
inverse. The numerical check warrants measuring CPU cost.

[Sparse teacher transfer](../../experiments/icml2027/list_student/README.md)
improved on the control that transferred only the probability of
repeats. The new fit tied ordinary hard-label training at 7,586
correct predictions and showed no clear loss advantage. The earlier
one-update reader remains ahead by 0.073085 nats.

[The updated working paper](../../paper/icml2027/main.pdf) and
[decision log](../../LONG_GOAL.md) now separate training gains,
context length and inference cost. At equal estimated optimizer
cost, the advantage of F2 over F1 differed by only 0.000009 nats
between 16K and 4K. The 95% interval includes zero.

[Streaming inverse protocol](../../experiments/icml2027/ridge_inverse/DESIGN.md)
fixes two numerical tests against matched direct solves and predictions.
The bound on read directions makes no guarantee about prediction loss.

[Regional memory study](../../experiments/icml2027/region_trust/DESIGN.md)
compares trust in contiguous and interleaved positions on existing
16K and packed 524K development inputs. The distance criterion also
requires a positive gain after omitting the three most favorable pairs.

[Paired CPU timing](../../experiments/icml2027/ridge_cost/README.md)
rules out a cost advantage for this four-step implementation. C4 took
6.16% longer than the exact solve through scoring. E retained the
better loss. Two steps took 16.7% less time with a larger loss penalty.

**[Registered a sparse student for the contextual teacher](../../experiments/icml2027/list_student/DESIGN.md)** · Keep the candidate list and readout size fixed. Compare what the student learns about the ordering of individual words with a control that only changes their combined probability.

**[Four steps passed the fixed-head approximation test](../../experiments/icml2027/ridge_binding/README.md)** · C4 gained 0.005090 nats over C2 on the same 64 histories. Both rotations hurt overall but the test of older associations failed. Measure the cost before adoption.

**[R0 met the CPU budget but missed the quality target](../../experiments/icml2027/stream_keys/README.md)** · Through 33 supplied tokens, it used 1.066 times the native CPU time. Lexical search alone scored better at similar cost. Keep GL as the low-cost reference.

**[Faster GR scoring saved about 0.9% through release](../../experiments/icml2027/sketch_service_pair/README.md)** · The eight-token comparison missed the speed criterion. All 528 predictions and losses agreed exactly. Both implementations still pay for the prompt states.

**[Skipping all local prompt keys cost 0.032531 nats](../../experiments/icml2027/stream_keys/README.md)** · R0 tied lexical search in overall correct predictions and lost quality on distant repeats. It did not retain GR's quality. The change also reset local counts and lexical history.

**[Feedback changed the probability of a new token](../../experiments/icml2027/unseen_pool/README.md)** · On first occurrences, refreshing the same head reduced loss by 0.230209 nats at 16K. We found no reliable improvement in choosing the correct new ID. All 72 effects were checked independently.

**[Older key associations and solver depth](../../experiments/icml2027/ridge_binding/README.md)** · The next study keeps the exact scorer fixed while comparing 1, 2, 4 and 8 iterations. Two rotations and a crop test the contribution of older memory.

**[Two solver iterations helped, with a small effect](../../experiments/icml2027/prefix_ridge/README.md)** · T gained 0.007500 nats over the original one-update reader. Keep that original reader under the registered rule. An exact solve gained 0.011907 nats and 21 hits on this panel. The contribution of older memory needs a separate check.

**[Can we skip the expensive prompt work?](../../experiments/icml2027/stream_keys/README.md)** · R0 keeps the lexical index and adds semantic keys only during the continuation. The protocol measures early and late language quality separately and charges the entire request in a fresh CPU comparison.

**[First-occurrence analysis registered](../../experiments/icml2027/unseen_pool/DESIGN.md)** · This analysis separates the probability that a token is new to the document from the probability of the correct ID among those new tokens. It uses the existing development panel.

**[One-read deployment gave opposite results across families](../../experiments/icml2027/first_read/README.md)** · At 16K, the first read of H2 had 2.17% higher loss than H1. The first read of flat F2 had 0.40% lower loss than F1. The immediate benefit of a second query remains unresolved.

**[Producing neural keys dominated CPU request time](../../experiments/icml2027/sketch_service/README.md)** · Including the network, the semantic reader used 3.53× native CPU time through 33 supplied tokens. The lexical reader used 1.08×. All four semantic cost checks failed.

[An address for every earlier event](../../experiments/icml2027/dot_code/README.md) · Four ways to spend 40 bytes on an individual key. The two-bit version is fixed as primary before measuring trained quality.

[Compressing earlier keys](../../experiments/icml2027/archive_report/README.md) · Content grouping helped on 61 of 64 histories against omitting older semantic keys. It missed the retention target. Storing the earlier write surprise in one byte passed its separate check.

[Second query on fixed hierarchical weights](../../experiments/icml2027/endpoint_correction/README.md) · H2 showed no resolved improvement from applying its second internal correction at 4K or 16K across 256 paired documents.

[Can one more linear update improve scores?](../../experiments/icml2027/prefix_ridge/README.md) · The next comparison keeps O's candidate list fixed. It includes an independent direct solver, calibration controls and a memory reset at 4K.

[How much can scoring explain?](../../experiments/icml2027/list_projection/README.md) · Applying the contextual teacher's scores to repeated words on the existing single-search list closed 61.60% of the development loss gap. A low-cost model still has to learn those scores.

[Which missing words matter?](../../experiments/icml2027/repeat_support/README.md) · Both readers already listed the answer on positions accounting for 667 of 694 additional repeat hits. [Isolated contextual scoring](../../experiments/icml2027/matched_increment/README.md) used 39.35× the CPU time of calibrated copy on the same inputs.

**[Use one learned update on the existing candidates](../../experiments/icml2027/competition/README.md)** · It retained 94.04% of the two-update loss gain on 64 histories. Refreshing the first prediction improved loss by another 0.004605 nats, below the prespecified threshold.

[Which part of the teacher fits into one lookup?](../../experiments/icml2027/list_projection/DESIGN.md) · Registered three probability assignments on the existing lists. The projection is a diagnostic that requires the teacher.

**[Trained reader replay took 67.26% less process CPU time](../../experiments/icml2027/sketch_stream_fast/README.md)** · All 16 pairs were faster. Identical losses on 16,384 targets. This covers the reader on precomputed neural inputs.

[Which predictions improved?](../../experiments/icml2027/relay_pair/step-25344/README.md) · The new chart shows paired accuracy and loss for each reader. The [service follow-up](../../experiments/icml2027/sketch_service_pair/DESIGN.md) defines how to measure complete requests if the lookup change qualifies.

**[All four Relay9 training jobs finished](cycle-four/relay9-25344/README.md)** · Follow scored 2.657467 loss. Credit reached 51.758% accuracy. [Against frozen contextual](../../experiments/icml2027/relay_pair/step-25344/README.md), Credit gained 228 correct predictions, with no demonstrated loss reduction.

**[Matched rerankers and independent checks](../../experiments/icml2027/competition/README.md)** · The three paths passed generated gradient checks. All reuse the original bounded list. Their scores on trained inputs are pending.

**[State refinement at fixed retrieval cost](../../experiments/icml2027/competition/DESIGN.md)** · Compare one and two updates on a single sparse candidate list. [Current decisions](../../LONG_GOAL.md) keep quality, cost and distant evidence separate.

**[One internal query preserved the fixed mixture](../../experiments/icml2027/query_blend/README.md)** · 2.621971 vs 2.622000 on the 64-document 16K panel. The mixture helped more than the second query. Its one-query cost remains unmeasured.

**[Faster serial reader on generated requests](../../experiments/icml2027/sketch_stream_fast/DESIGN.md)** · The two CPU fixtures ran 3.08× and 2.71× faster. The trained-input comparison requires a full numerical audit before cost measurement.

**[Online trust in distant votes passed the 16K checks](../../experiments/icml2027/vote_state/README.md)** · On 240 histories the rule saved 0.00583 nats over keeping all votes. It did not clearly beat simpler alternatives on 40 packed 524K histories.

**[Which repeated words are in reach?](../../experiments/icml2027/repeat_support/DESIGN.md)** · Freeze the candidate-list decomposition and [isolated CPU timing](../../experiments/icml2027/matched_increment/DESIGN.md) before examining the overlap between bounded and contextual lists.

**[A 4K decoder can recover much of the bounded reader's 16K performance](../../experiments/icml2027/sketch_local/README.md)** · Extending lexical memory alone saved 0.07988 nats and added 182 hits. The gap to full-window bounded feedback was 0.01196. The gap to full contextual memory remained 0.32930.

**[The first semantic lookup helped, revising its address remains unproven](../../experiments/icml2027/sketch_trial/README.md)** · On 64 histories, one lookup saved 0.04178 nats over lexical memory. Feedback saved only 0.00032 over a second fixed query. The full contextual reader retained a 0.31734 lead.

**[Freeze the test of online trust in distant evidence](../../experiments/icml2027/vote_state/DESIGN.md)** · Update the share given to distant words from previously accepted predictions. Compare the same rule on 240 ordinary histories and 40 packed histories. No additional model pass or new training is involved.

**[Distant short matches beat scrambling but failed the abstention test](../../experiments/icml2027/remote_abstain/README.md)** · All 20 reciprocal pairs favored intact votes over scrambled words. Only eight favored intact over returning their mass to the native reader. The latter interval spans zero.

**[Repair a numerical dependence on candidate packing](../../experiments/icml2027/sketch_layout/README.md)** · The equality check stopped the first run before aggregation. Recompute every final F and R score in fixed feature order and compare with the original arithmetic. The fitted heads and decision thresholds stay fixed.

**[Freeze a direct test of distant copy votes](../../experiments/icml2027/remote_abstain/DESIGN.md)** · Keep every local vote unchanged. Return the distant mass to F2 or rotate only its words at fixed weights. This follow-up reuses the same 40 development histories.

**[CPU cost of the bounded reader](../../experiments/icml2027/sketch_cost/README.md)** · Prompt projection and feature packing cut the single-search time to 208.15 ms and the feedback time to 346.87 ms per request. The second search still costs 138.73 ms extra on this 16K schedule. These measurements exclude model inference.

**[Disrupting distant short matches increased loss](../../experiments/icml2027/remote_value/TABLES.md)** · On 40 packed histories the short-match penalty was 0.007784 nats per target. The combined test and the comparison against a recent-only index remain unresolved. The intervention changes an external copy index while F2 retains its 4K window.

**[The bounded readers are frozen](../../experiments/icml2027/sketch_fit/README.md)** · On 48 training-validation histories the revised query gave the lowest loss, while the single search made 28 more correct predictions. All four policies advance to the fixed development comparison.

**[A known limit on the 524K archive comparison](../../experiments/icml2027/remote_value/LIMIT.md)** · The earlier 20-pair panel cannot establish a joint advantage over a recent-only policy. The [offline replay](../../experiments/icml2027/remote_value/DESIGN.md) will test whether changing only the retrieved words alters predictions.

**[Follow has the lowest loss, Credit the most hits](cycle-four/relay9-19200/README.md)** · After 7.55B additional training positions per reader, their differences remain unresolved. Confidence, Follow and Credit each lead Plain on loss and accuracy across the same 64 histories.

**[The fixed mixture corrected 205 more next tokens](../../experiments/icml2027/mixture_followup/GREEDY.md)** · On 172 additional histories the Credit blend improved over contextual alone by 0.466 percentage points. Its accuracy lead over Follow was one token out of 44,032.

**[Test a smaller archive](../../experiments/icml2027/archive_read/DESIGN.md)** · The proposed memory stores 495 KiB of older entries for the same 16K comparison. [Arithmetic](../../experiments/icml2027/archive_work/BUDGET.md) includes the scalar scans. Trained quality and actual serving cost remain open.

**[Aligned older keys helped the 4K decoder](../../experiments/icml2027/crossed_history/README.md)** · With a 16K word history, adding older keys saved 0.140615 nats. The aligned archive beat a rotated control by 0.127495. It still requires 15 MiB of older states and their computation. [All 12 contrasts](../../experiments/icml2027/crossed_history/comparison.svg).

**[The reader mixture improved on both development groups](../../experiments/icml2027/mixture_followup/README.md)** · Fixed F2 and 25% Credit lowered loss by 0.013147 nats on 172 further histories. Plain retained 86% of the improvement. [Paired chart](../../experiments/icml2027/mixture_followup/comparison.svg) · [All comparisons](../../experiments/icml2027/mixture_followup/TABLES.md).

**[Measure the cost of producing the keys](../../experiments/icml2027/sketch_service/DESIGN.md)** · Ordinary F2 skips prompt decoding. The combined reader pays for all 3,840 local prompt states. The [four-path CPU check](../../experiments/icml2027/sketch_service/README.md) passed on a generated F2. Trained timings are pending.

**[One index for local and older evidence](../../experiments/icml2027/sketch_shared/README.md)** · The 16K/4K reader uses **7.33 MB** of index storage versus 13.52 MB for two separate indexes and 7.42 MB for the full bounded reader. [Generated parity checks](../../experiments/icml2027/sketch_stream/README.md) precede real quality and timing measurements.

**[One query showed no clear CPU speed advantage](../../experiments/icml2027/query_latency/README.md)** · With a 4K neural crop and 16K lexical memory, one query was faster on **6 of 16** short requests at both registered cuts. Its one extra hit in 528 leaves prediction quality unresolved. The timings exclude the transferred reader.

**[Longer lexical memory with 4K neural input](../../experiments/icml2027/sketch_local/DESIGN.md)** · The comparison tests whether a 16K word index and a short semantic reader improve on both components. It keeps the training-only fits fixed. The [reference implementation](../../experiments/icml2027/sketch_local/README.md) uses fewer projected states and more index storage. Predictive quality and latency remain open.

**[All four trained readers improve on the second external read](cycle-four/relay9-12800/README.md)** · At the 5.03B-position mark Credit scored **2.663397 nats and 51.57%** top one. Follow at 2.664349 remains close. Training gives the second output seven times the loss weight of the first. [Paired intervals](cycle-four/relay9-12800/TABLES.md) describe the 64 reused histories.

**[Independent checks for the reader comparison](../../experiments/icml2027/query_blend/README.md)** · The second calculation checks full-vocabulary greedy predictions and probabilities. The [retrieval diagnostic](../../experiments/icml2027/query_support/README.md) measures changes to the positions and words available to the two readers. These are checks on the method. Trained scores are pending.

**[Testing whether the blend keeps its gain with one neural query](../../experiments/icml2027/query_blend/DESIGN.md)** · Compare the two neural query counts at fixed F2 weights and fixed 75/25 mixture. Use Plain alongside Credit and separate each head's initial and final external reads. This study measures prediction quality on familiar text. The [serial CPU comparison](../../experiments/icml2027/query_latency/DESIGN.md) covers different, simpler forecasts.

**[Updated paper and evidence](../../paper/icml2027/main.pdf)** · Tables 45–48 separate the 16K contextual reader, longer lookup, the frozen query and the two-reader mixture. The main text remains eight pages. [Reproduction checks](../../paper/icml2027/README.md) cover 55 tables and 302 rows. This is an unsubmitted working draft.

**[One neural query retains F2's observed quality](../../experiments/icml2027/query_profile/README.md)** · At 16K the second query changed contextual loss from **2.640210 to 2.640240**. Its simultaneous upper limit on improvement is **0.000579 nats**, below the 0.01 target. The equal-query F1 versus F2 comparison remains unresolved. [Numerical clarification for cropped histories](../../experiments/icml2027/crossed_history/MISSING.md).

**[Testing a short model with a long lexical store](../../experiments/icml2027/crossed_history/README.md)** · The next comparison holds F2 at 4K while varying whether the older 12K positions supply words, neural states or both. The [equal-query comparison](../../experiments/icml2027/query_profile/DESIGN.md) asks which trained weights to serve if the second neural query is removed.

**[Longer lookup with short neural input](../../experiments/icml2027/history_profile/README.md)** · With a 4K neural input, 16K calibrated lookup saved **0.08584 nats** on F2. The full contextual reader gained **0.15290** by extending both inputs. It lost ground on unseen tokens. The [75/25 blend](../../experiments/icml2027/mixture_transfer/GREEDY.md) corrected 195 contextual mistakes and introduced 107 for **50.903%** top-one accuracy.

**[What remains with matched mixture weights](../../experiments/icml2027/mixture_transfer/FIXED.md)** · Plain retains 88.5% of the selected blend's loss improvement over contextual F2. Credit saves a further **0.00210 nats**. Its second external read saves **0.00552** over its first. The [address and history controls](../../experiments/icml2027/sketch_intervention/DESIGN.md) test whether the search itself adds useful information at a fixed budget.

**[One decoder and two probability readers](../../experiments/icml2027/mixture_transfer/README.md)** · A fixed 75% contextual and 25% Credit mixture scored **2.62200 nats**. It beat frozen contextual F2 on 55 of 64 reused documents. Nearby weights remain unresolved. [A separate 112-byte posterior](../../experiments/icml2027/mass_feedback/README.md) improved predictions on unseen words but increased overall loss.

**[Four trained readers at step 6,400](cycle-four/relay9-6400/README.md)** · Follow and Credit are close at **2.67620** and **2.67667** nats. Their ranking remains uncertain. All four native predictions have deteriorated since step zero. [The next matched comparison](../../experiments/icml2027/sketch_trial/DESIGN.md) holds the search budget fixed and tests whether changing a query retrieves more useful evidence.

**[Credit leads at 4,096](cycle-four/relay9-4096/README.md)** · Among the four trained readers, Credit reached 2.68082 nats and 51.42% top one. Its loss leads over all three alternatives survived adjustment at this step. QR7 F1 still averages below abstention on [command tasks](cycle-four/qr7-61440/README.md).

**[More correct top choices and higher loss](../../experiments/icml2027/relay_pair/step-2048/README.md)** · Credit got 111 more tokens right than offline F2 with contextual reading, but lost 0.04791 nats per target. A [separate history breakdown](../../experiments/icml2027/history_strata/README.md) shows where the offline system improves on calibrated copy and what it gives up on unseen words.

**[F2 with an external contextual reader](../../experiments/icml2027/context_trial/README.md)** · At 16K the full reader beat calibrated copy on all 64 development texts. It improved loss by 0.40072 nats and accuracy by 4.35 percentage points. Its closest alternative remains statistically tied. Search cost and distant-evidence use are still open.

**[Relay9 through step 2,048](cycle-four/relay9-2048/README.md)** · Credit scored 2.68815 nats and 51.04% top-one accuracy. Its loss difference from Confidence remains unresolved on the 64 reused development documents. An additional external read helped all four trained readers.

**[One internal query and two external reads](DAY-2027-01-02.md#0300-utc--two-different-reasons-to-make-another-query)** · On 240 development texts a single F2 query with calibrated sparse prediction matched intact F2 within 0.0001 nats. On the separate [Relay9 panel](cycle-four/relay9-1024/README.md), Credit gained 0.0242 nats from its second external read at step 1,024. The difference between the two leading trained readers is still unresolved.

**[Faster ordinary-text requests](../../experiments/icml2027/calibrated_latency/TABLES.md)** · A 4K neural prefix and 16K sparse index beat full native prefill through eight accepted tokens by **1.514×** and through request close by **1.136×** on CPU. The [crossed history design](../../experiments/icml2027/width_trial/DESIGN.md) separates the two sources of context.

**[Four training jobs and a contextual reader](DAY-2027-01-02.md)** · F1 made fewer false copies in the QR7 development run. The four original checkpoints are complete. F2 remains the language baseline. A [same-prefix comparison](../../experiments/icml2027/context_trial/DESIGN.md) will test whether a richer external reader beats calibrated sparse lookup.

**[Calibrated lookup and complete D2 updates](DAY-2027-01-01.md#2055-utc--calibrated-lookup-and-complete-d2-updates)** · [Calibration](../../experiments/icml2027/calibration_report/README.md) reduced 16K loss by 0.03560 nats with the same 4K neural input. [Generated timing](../../experiments/icml2027/combined_device/TABLES.md) improved 15.48%. The [38-page paper draft](../../paper/icml2027/main.pdf) separates ordinary gains from uncertainty beyond 262K.

**[Two faster components and a failed repair](DAY-2027-01-01.md#1708-utc--two-faster-components-and-a-failed-repair)** · [Teacher capture and decoder refresh](../../experiments/icml2027/reuse_summary/TABLES.md) measured **2.665×** and **1.017×** on their respective components. The complete update awaits measurement. [Restarting a distant continuation](../../experiments/icml2027/alignment_repair/TABLES.md) failed the joint criterion.

**[One read and the cost of repeat work](DAY-2027-01-01.md#1642-utc--one-read-and-the-cost-of-repeat-work)** · F2 retained a **0.4011%** development loss advantage at one read. The [36-page paper draft](../../paper/icml2027/main.pdf) includes the controls. A [registered eight-card comparison](../../experiments/icml2027/reuse_device/DESIGN.md) will test two remaining sources of training cost.

**[Full update replay and predictive memory](DAY-2027-01-01.md#1622-utc--full-update-replay-and-predictive-memory)** · [D2 replay](../../experiments/icml2027/graph_device/TABLES.md) reached **137,633 positions/s** on generated 131K rows, **1.7529×** the control. [One read](../../experiments/icml2027/first_latency/TABLES.md) gave no consistent full-request CPU advantage. [Opening associations](../../experiments/icml2027/remote_association/TABLES.md) were inconclusive. The [learned distance](../../experiments/icml2027/quadratic_trial/TABLES.md) failed its test.

**[One read at inference and replaying the decoder](DAY-2027-01-01.md#1522-utc--one-read-at-inference-and-replaying-the-decoder)** · F2 retained a [0.4011% reduction at equal reads](../../experiments/icml2027/first_read/TABLES.md). [Decoder replay](../../experiments/icml2027/unit_summary/TABLES.md) was 3.003× faster in isolation. Integrated speed is pending. All [six tiny language models](../../experiments/icml2027/soft_pairs/TABLES.md) found the pages and failed to compare their values reliably.

**[Strict replay and the speed gap](DAY-2027-01-01.md#1441-utc--strict-replay-and-the-training-speed-gap)** · D2 passed all five comparisons exactly. Its [generated 131K rate](../../experiments/icml2027/stable_device/TABLES.md) of 78,518 positions/s fell below the 131,558 four-student reference. A frozen readout reached 177/192 on aligned examples, while all 12 end-to-end fits scored 96/192. See the [updated appendix](../../paper/icml2027/main.pdf).

**[A shortcut after retrieval](DAY-2027-01-01.md#1312-utc--combining-retrieved-values-and-rechecking-d2)** · Moving both values together preserved all 192 answers. Moving them apart cut accuracy in half. The [generated controls](../../experiments/icml2027/pair_probability/TABLES.md) leave generalization to learned features open. The [D2 recheck](../../experiments/icml2027/stable_device/README.md) is ready for hardware.

**[Fixed weights and a hardware check](DAY-2027-01-01.md#1239-utc--checkpoint-evidence-and-a-failed-d2-comparison)** · F2 leads F1 after training. Turning off F2’s [second correction](../../experiments/icml2027/endpoint_correction/TABLES.md) at inference barely changed ordinary development loss. A different [two-step D2 implementation](../../experiments/icml2027/diagnostic_summary/TABLES.md) failed its numerical check. Timing stays on hold. The [working paper](../../paper/icml2027/main.pdf) covers the four completed 10B runs.

**[All four readers completed 10B positions](DAY-2027-01-01.md#1200-utc--four-readers-finish-10b-positions)** · F2 leads in ordinary language modeling by 0.419% [0.229%, 0.603%] over F1 at the same estimated optimizer cost. The [four-stage comparison](../../experiments/icml2027/stage_results/README.md) shows 40/40 original facts for every reader at 524K. The [opening exchange](../../experiments/icml2027/opening_influence/TABLES.md) and [4K reader with a sparse index](../../experiments/icml2027/short_endpoint/TABLES.md) leave the benefit of using more than 262K unresolved. Larger training stays on hold.

**[Three completed 10B runs](DAY-2027-01-01.md#0846-utc--three-readers-complete-10b-positions)** · F2 leads F1 on ordinary text by 0.408% at equal exposure. Both recovered 40 of 40 distant original values. Both located every operand on the [262K arithmetic task](../../experiments/icml2027/sums_262/README.md), where F1 generated 8 of 160 complete sums and F2 generated none. H2 was still training.

**[Three matched stages](../../experiments/icml2027/stage_results/README.md)** · F2 has the lowest ordinary loss. At 262K its cost-adjusted gain over F1 is 0.341% against a 0.5% target. The [revision comparison](../../experiments/icml2027/read_factorial/README.md) favors H/L on average. The [proposed data change](../../experiments/icml2027/paired_tails/README.md) could supply 34.94 times as many long-history targets, mostly from math. All four original training runs were above 9B positions at 06:35 UTC.

**[What can another query change?](../../experiments/icml2027/read_envelope/README.md)** · [Appendix J](../../paper/icml2027/main.pdf) bounds the number of background pages able to receive a large raw linear weight. The [four thresholds](../../experiments/icml2027/read_envelope/TABLES.md) apply to a fixed prefix. They imply no limit on exact retrieval or answer accuracy.

**[Working paper through 262K](../../paper/icml2027/main.pdf)** · The [new tables](../../paper/icml2027/README.md) distinguish language loss from exact retrieval and revised facts. Three readers were training at 524K and one was queued at 05:36 UTC. The draft remains internal.

**[Four matched 262K endpoints](DAY-2027-01-01.md#0520-utc--all-four-262k-results)** · F2 led on ordinary development loss. The estimated 0.3406% gain at common training cost was below the 0.5% target. H2 answered 35 of 40 revisions correctly. Each reader lost to the 4K crop on packed targets.

**[F2 on two continuous sources beyond 262K](DAY-2027-01-01.md#0443-utc--two-real-sources-beyond-262k)** · At 11,650, both sources favored the shorter input. The opening exchange gave inconsistent signs. Two-rank synthetic training checks reproduced updates and restarts with both proposed optimizations.

**[A 4 MiB continuation index at 524K](DAY-2027-01-01.md#0404-utc--four-mib-for-the-524k-continuation-index)** · Both compact variants reproduced the reference outputs. Neither passed the timing criterion. Favor removal on insertion when memory is the constraint. F1 passed 9.28B positions.

**[Most of the CPU saving comes from prefill](DAY-2027-01-01.md#0343-utc--where-the-shorter-reader-saves-time)** · F2 used 58.95% less total process CPU time with a short neural prompt and full 262K index on one generated case. The 64 forced decisions alone saved 0.28%. GPU performance remains unmeasured for this comparison.

**[Three readers have verified 524K starts](DAY-2027-01-01.md#0320-utc--keeping-recent-evidence-while-using-a-longer-index)** · A replay on training histories kept every span within a quarter bit of the nearby predictor. The simpler scalar mixture remained competitive. Final development evidence is pending.

**[H1 joins F1 and F2 at 524K](DAY-2027-01-01.md#0255-utc--three-readers-at-524k-and-the-qwen-comparison)** · At step 11,650 F2 scored 1.30189 bits per target byte versus 0.56448 for Qwen3.5-4B. An online cache reduced the difference from 0.73741 to 0.60312. All 16 gaps still favor Qwen.

**[F1 and F2 enter 524K training](DAY-2027-01-01.md#0236-utc--f2-passes-both-gates-and-starts-524k-training)** · The ordinary advantage for F2 was 0.01436 nats at 8.926B positions. A [causal context mixture](../../experiments/icml2027/context_mixture/README.md) beat both fixed views on ordinary text through the first five checkpoints. Its advantage over 4K on long histories remains uncertain.

**[First matched 262K panel](DAY-2027-01-01.md#0214-utc--first-matched-262k-panel-and-f1-at-524k)** · F2 led on ordinary development loss at 3.70007. All four readers predicted the matched suffix worse under the full history than at 4K despite perfect planted retrieval. F1 entered 524K training after 8.926B positions.

**[Separate capacity confirmed at 01:43 UTC](DAY-2027-01-01.md#0143-utc--separate-qr7-capacity-confirmed)** · 32 original H100s and 32 temporary QR7 H100s were running. The [combined account](../../experiments/icml2027/qr7_account/TABLES.md) includes all reservations. F1 has processed 8.855B of 10B positions. Its next development evaluation is at step 11,650.

**[Earlier resource hold at 01:29 UTC](DAY-2027-01-01.md#0129-utc--four-more-eight-card-requests-on-the-shared-project)** · The four training readers were running on 32 H100s. Another controller started four additional eight-card requests. The shared inventory reached 64. The training controller paused admissions until the scope was confirmed.

**[Protected sparse copying](../../experiments/icml2027/mass_floor/TRAINING.md)** lowered loss by 0.00579 nats versus the near reader on 131K training histories at one checkpoint and neural length. Just 14 of 36 pairs improved. The uncapped alternative had lower mean loss and exceeded the quarter-bit allowance in 16 of 72 histories. The [authorized QR7 profile](../../experiments/icml2027/commitment_review/README.md) ended at 01:22:47 UTC.

**[The next 262K checks](DAY-2027-01-01.md#0105-utc--three-checks-before-the-262k-decision)** include short neural input with a long sparse index and a matched arithmetic comparison where both operands are distant. Training remains on the four original seed-42 workers. No measured gain is claimed from the new controls.

**Distant copying trades average loss for protection on individual passages.** The [capped rule](../../experiments/icml2027/interval_copy/TABLES.md) met its span limit on all 72 training histories but lost 0.001266 nats per target to the same votes without clipping. [Halving the old linear state](../../experiments/icml2027/aged_linear/TABLES.md) left a small, uncertain benefit after accounting for decoder normalization. The four 262K runs continue unchanged.

**[January 1](DAY-2027-01-01.md)** · Four workers are training at 262K. The check of all [three long-width input profiles](../../experiments/icml2027/state_packets/README.md) matched the expected native inputs. The next [sparse experiment](../../experiments/icml2027/interval_copy/DESIGN.md) limits the loss from remote votes within any contiguous span.

**Round four reached [500.2938 credited H100-hours](cycle-four/README.md#december-31--training-credit-exceeds-500-hours).** H1 finished its first 120 updates at 262K with ordinary 16K NLL of 3.85298. H2's corresponding measurement is pending. Each run still targets 10B positions.

**Prompt processing accounts for most of the measured cost difference.** With both queries and a complete 131K lexical index, cutting F2's neural prefix to 65K saved [22.14% of total CPU time](../../experiments/icml2027/aligned_span/README.md) on the generated workload. This comparison gives no GPU or language quality result.

**All four readers finished 131K training.** [F2 had the lowest ordinary 16K loss](cycle-four/README.md#december-31--all-four-readers-finish-131k-training) at 3.72807. H2 chose the latest revision most often, in 34 of 40 prompts. Every model had higher loss on full constructed 131K histories than on the final 4K. The [same-history comparison](../../experiments/icml2027/fixed_131/TABLES.md) found no clear improvement in F2's use of distant history over the 131K training stage.

**Does the second query earn its cost?** F2 beat both observed F1 controls at the [primary 11,264 comparison](../../experiments/icml2027/wide_clock/TABLES.md). At the [131K stage endpoint](../../experiments/icml2027/terminal_cost/TABLES.md), F2's estimated ordinary advantage was 0.3594% [0.1709%, 0.5397%] at matched optimizer time. This remains below the required lower bound. [Qwen3.5-4B](../../experiments/icml2027/shared_stages/README.md) led every reader on all 16 shared texts.

**First 262K flat profiles.** At 8.356B training positions, F2 scored [3.70007 against F1's 3.71614](cycle-four/README.md#december-31--flat-readers-at-the-first-262k-profile) on ordinary 16K text. The next [controlled measurement](../../experiments/icml2027/short_reader_262/DESIGN.md) asks how much neural context the sparse lookup actually needs.

**Training at 262K.** F1 reached [8.356B positions](cycle-four/README.md#december-31--first-262k-profile). Its 262K training speed was within 0.1% of the 131K measurement, with 46.59% periodic activity and 8.44 GiB mean memory per card. Whether the larger context improves prediction remains open.

**Decoding at 131K.** Preparing BF16 weights once and updating the projections one token at a time cut [one-thread CPU time](../../experiments/icml2027/aligned_time/README.md) by a paired median of 28.65%. Retaining the original attention dimensions removed the observed discrepancy on two generated prompts. The evaluation decoder and training configuration remain unchanged.

**What earns its cost?** F2 leads F1 by [0.01215 nats at equal estimated training time](../../experiments/icml2027/wide_clock/TABLES.md) at the interim 131K checkpoint. That lead depends on interpolation. With the neural reader fixed, a [small budget for distant exact matches](../../experiments/icml2027/guard_risk/README.md) lowered average loss. Three pairs account for 71.7% of positive pair gains and 44 of 72 training histories regressed.

**F2 after 131K training.** The [linear state carries information from beyond 65K](../../experiments/icml2027/source_131/README.md). On 72 later training histories the full reader scored 3.51977 nats per target at 131K and 3.51810 at 65K, with no clear difference. A [separate index comparison](../../experiments/icml2027/read_cost_131/README.md) favored 65K neural context with a 131K index. The extra gain from *extending the index itself* remained uncertain. These results are exploratory.

**Flat readers after 131K training.** F2's ordinary development loss was [0.3845% below F1](cycle-four/README.md#december-31--flat-readers-after-131k-training) at step 11,394. All six matched estimates favored F2. None resolved the extra benefit of extending 4K to 16K. [Qwen3.5-4B still leads](../../experiments/icml2027/shared_stages/TRAJECTORY.md) on all 16 shared 4K texts.

**During 131K training.** The two flat readers reached step 11,264. F2 leads F1 by [0.463% on ordinary text](../../experiments/icml2027/wide_language/README.md). The 95% interval includes the 0.5% target. The [mechanism checks](cycle-four/README.md#december-31--ordinary-language-at-11264) separate distant memory, the second query and the cost of exact history lookup. These are development observations.

**First 131K profile.** At the same 7.0304B positions F2 leads F1 on ordinary 16K prediction by 0.01953 nats per target. All four readers score worse with all 131K positions than with 4K on [constructed development histories](../../experiments/icml2027/window_gain/SUMMARY.md). H2 picks the latest version of a fact in 35 of 40 cases. These results come from one training seed.

See the [daily record](DAY-2026-12-31.md) and [round-four comparisons](cycle-four/README.md) for training beyond 65K. The original 38 screens below document how the current readers were selected. The [ordinary text results](../../experiments/icml2027/wide_language/TABLES.md) test prediction at matched training positions. The [strict-distance study](../../experiments/icml2027/source_131/README.md) asks what information the reader can use beyond 65K. Neither is a sealed test result.

## Original screen registry

[Next training round](NEXT-ROUND.md) · [Experiment protocol](../../PLAN.md) · [Dated updates](STATUS.md) · [Paper draft](../../paper/icml2027/main.pdf)

**38 of 38 screens have verified endpoints.** The [six objective runs](objective/README.md) chose the training loss. The table includes the other 32 completed variants. Each used eight H100s, seed 42, 512 updates and 268,435,456 positions. Their combined scheduler bill including the six objective runs was 78.80 H100-hours. Pilot, additional evaluation, active and queued jobs are excluded.

## Which results lead at equal positions?

| Measurement | Best observed development value |
|---|---|
| Lowest causal 16K NLL | [S37](screens/s37-sparse-s42.json) (6.0106) |
| Most exact linked answers | [S22](screens/s22-persistent-s42.json) (245/512) |
| Highest net single-key recovery | [S27](screens/s27-flat-s42.json), [S28](screens/s28-flat-loop-s42.json) (11/40) |
| Highest measured training rate | [S37](screens/s37-sparse-s42.json) (469,385 positions/s) |

These leaders use one training seed. The [nomination rule](../../experiments/icml2027/nomination/README.md) uses a complete roster, qualified profiles and separate classes for single-pass and repeated state updates. A positive 4K minus 16K NLL means the longer prefix helped on the same suffix. Single-key net subtracts exact recoveries after removing evidence. The two languages each have 20 trials.

Only 2 of 32 variants had lower loss at 16K than at 4K. This counts the direction of the change on the same last 256 tokens of each document. Small differences can arise from sampling variation. Longer prefixes and retrieval accuracy measure different capabilities.

On the eight-board telemetry for updates 21–120, **28 of 32** variants averaged above 90% on both GPU busy time and board memory. Across the entire recorded jobs, including startup, validation and saves, **0 of 32** met both targets. Busy time counts running kernels. See the [matrix throughput and memory table](screens/README.md) for the cost of each design.

## Published 16K screens

| Screen | 16K NLL ↓ | 4K − 16K ↑ | Linked exact / 512 | Net EN / ZH | Profile positions/s | H100-hours |
|---|---:|---:|---:|---:|---:|---:|
| [s07 evidence](screens/s07-evidence-s42.json) | 7.5768 | -0.001763 | 0 | 0 / 0 | 416,551 | 1.951 |
| [s08 pointer](screens/s08-pointer-s42.json) | 7.4289 | -0.076318 | 0 | 0 / 0 | 416,769 | 1.951 |
| [s09 forget](screens/s09-forget-s42.json) | 7.6144 | -0.129559 | 0 | 0 / 0 | 412,664 | 1.944 |
| [s10 write](screens/s10-write-s42.json) | 7.4041 | -0.088212 | 0 | 0 / 0 | 411,781 | 1.978 |
| [s11 gated](screens/s11-gated-s42.json) | 7.4167 | -0.085677 | 0 | 0 / 0 | 414,081 | 1.964 |
| [s12 add-unadjusted](screens/s12-add-unadjusted-s42.json) | 7.7472 | -0.064677 | 0 | 0 / 0 | 420,482 | 1.904 |
| [s13 gated-unadjusted](screens/s13-gated-unadjusted-s42.json) | 7.4455 | -0.079626 | 0 | 0 / 0 | 414,940 | 1.940 |
| [s14 index](screens/s14-index-s42.json) | 7.2916 | -0.118482 | 0 | 0 / 0 | 418,157 | 1.947 |
| [s15 recent](screens/s15-recent-s42.json) | 7.0390 | -0.003490 | 0 | 0 / 0 | 420,940 | 1.918 |
| [s16 linear](screens/s16-linear-s42.json) | 7.4701 | -0.001077 | 0 | 0 / 0 | 421,905 | 1.918 |
| [s17 lexical](screens/s17-lexical-s42.json) | 7.0744 | -0.011729 | 235 | 1 / 3 | 421,739 | 1.938 |
| [s18 subtraction](screens/s18-subtraction-s42.json) | 7.4553 | -0.099291 | 0 | 0 / 0 | 420,160 | 1.922 |
| [s19 uncorrected](screens/s19-uncorrected-s42.json) | 7.5089 | -0.077284 | 0 | 0 / 0 | 420,602 | 1.931 |
| [s20 resident](screens/s20-resident-s42.json) | 7.1924 | -0.001692 | 0 | 0 / 0 | 405,890 | 1.978 |
| [s21 local](screens/s21-local-s42.json) | 7.0249 | -0.009469 | 242 | 2 / 4 | 410,460 | 1.991 |
| [s22 persistent](screens/s22-persistent-s42.json) | 7.0363 | -0.010554 | 245 | 4 / 5 | 411,112 | 2.000 |
| [s23 latent](screens/s23-latent-s42.json) | 7.0571 | -0.006549 | 238 | 1 / 2 | 348,682 | 2.289 |
| [s24 latent-persistent](screens/s24-latent-persistent-s42.json) | 7.0380 | -0.006575 | 229 | 1 / 5 | 348,930 | 2.491 |
| [s25 hl-ar](screens/s25-hl-ar-s42.json) | 6.9662 | +0.000125 | 242 | 4 / 2 | 366,933 | 2.047 |
| [s26 hl-ar-loop](screens/s26-hl-ar-loop-s42.json) | 6.9548 | -0.013071 | 236 | 1 / 5 | 360,934 | 2.118 |
| [s27 flat](screens/s27-flat-s42.json) | 6.9757 | -0.024057 | 217 | 3 / 8 | 417,887 | 2.309 |
| [s28 flat-loop](screens/s28-flat-loop-s42.json) | 6.9672 | -0.021066 | 221 | 4 / 7 | 409,380 | 2.362 |
| [s29 flat-ar](screens/s29-flat-ar-s42.json) | 6.6824 | -0.025287 | 221 | 0 / 7 | 361,071 | 2.302 |
| [s30 flat-ar-loop](screens/s30-flat-ar-loop-s42.json) | 6.6271 | -0.035413 | 219 | 0 / 6 | 357,389 | 2.304 |
| [s31 one](screens/s31-one-s42.json) | 7.0639 | -0.013018 | 243 | 3 / 4 | 417,800 | 1.944 |
| [s32 four](screens/s32-four-s42.json) | 7.0478 | -0.010336 | 240 | 1 / 3 | 410,106 | 1.980 |
| [s33 untied](screens/s33-untied-s42.json) | 7.0671 | -0.009973 | 232 | 1 / 4 | 411,347 | 1.967 |
| [s34 dense](screens/s34-dense-s42.json) | 6.6297 | -0.046570 | 0 | 0 / 0 | 424,391 | 1.773 |
| [s35 window](screens/s35-window-s42.json) | 6.0480 | +0.000014 | 0 | 0 / 0 | 129,725 | 5.056 |
| [s36 linear](screens/s36-linear-s42.json) | 6.7754 | -0.031071 | 0 | 0 / 0 | 404,951 | 1.916 |
| [s37 sparse](screens/s37-sparse-s42.json) | 6.0106 | -0.006928 | 0 | 0 / 0 | 469,385 | 1.840 |
| [s38 hybrid](screens/s38-hybrid-s42.json) | 6.0271 | -0.004722 | 0 | 0 / 0 | 310,590 | 2.636 |

## Interpreting the evidence

The [original pilot](phase-a/README.md#end-of-the-original-16k-curriculum) stopped at its 16K gate. The new comparisons separate [page lookup](screens/CONDITIONAL.md), [prefix order](screens/CONTEXT.md), [state updates](screens/STATE.md), [token decoding](screens/DECODER.md) and [the H/L stack](screens/STACK.md). See the [full screen table](screens/README.md) for the linked task breakdown, activity and memory.

The [hardware and budget report](qualification/README.md) distinguishes synthetic checks from model evidence. None of these 16K screens establishes 524K performance or superiority over an external model.

Regenerate from the repository root with `python scripts/icml2027-progress.py`. Add `--check` for a read-only consistency check.
