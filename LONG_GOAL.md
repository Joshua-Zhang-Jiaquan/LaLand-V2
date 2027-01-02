# LaLand-V2 long-term research goal

**Active through the four-week research window.** The target is to improve both language prediction and precise retrieval beyond 262,144 tokens while retaining the cost advantages of sparse and linear attention. Compare a repeated-state reader with the strongest eligible single-pass model. Keep the two-model hierarchy and token diffusion as testable options. A negative result is a valid conclusion. The current external target is [Qwen3.5-4B](experiments/icml2027/qwen4b/README.md) with up to 1B student parameters, or 2B total for H/L. The [35B](HL.md#locked-comparison) and [9B](experiments/icml2027/iterative/COMPARISON.md) protocols are historical.

## January 2 development decision

Keep flat F2 at step 11,778 frozen. An overall advantage for a model
trained with two reads would not show that it used a longer history.
At the [last common optimizer budget](experiments/icml2027/terminal_cost/TABLES.md),
F2 reduced loss relative to F1 by 0.015476 nats at 16K and by
0.015467 at 4K. The difference was 0.000009 [−0.001760, +0.001761].
Continue with matched changes to the reader. Keep confirmation, scale
transfer and the standalone 524K test closed.

| Research question | Evidence | Decision |
|---|---|---|
| Which prediction should we try to match? | With one internal query, the [frozen probability blend](experiments/icml2027/query_blend/README.md) scored 2.621971 nats on 64 histories. With both it scored 2.622000. | Retain the single-query version as a candidate. Both versions use two external forecasts and their own evidence processing. Measure total cost before recommending deployment. |
| How does joint training change prediction? | [Four trained readers](experiments/icml2027/relay_pair/step-25344/README.md) gained 129 to 228 correct choices against the frozen contextual system. Their mean losses were higher. | Keep Follow and Credit as controls. Track loss and top-choice accuracy separately. Treat unequal training budgets as a limitation. |
| Does refining a bounded score help? | [One update](experiments/icml2027/competition/README.md) recovered 94.04% of the observed improvement from two. Refreshing the probabilities added 0.004605 nats over one fitted update, below the 0.010 target. | Keep O as the one-update baseline. Test [transfer from a stronger teacher](experiments/icml2027/list_student/DESIGN.md) on the existing one-search lists. |
| Can a repeated read save time? | [Four steps](experiments/icml2027/ridge_binding/README.md) gained 0.005090 nats over two. Their [paired CPU time](experiments/icml2027/ridge_cost/README.md) exceeded a direct solve by 6.16%. | Use the exact solve for quality and two steps as the lower-cost control. Check [one correction to an inverse memory](experiments/icml2027/ridge_inverse/DESIGN.md) before another timing trial. |
| What information is worth storing? | With a 4K neural reader and 16K lexical history, [clustered keys](experiments/icml2027/archive_report/README.md) saved 0.089263 nats over omitting the old keys and lost 0.051352 versus the aligned archive. | Keep the old association available in the reference. Test [individual dot products](experiments/icml2027/dot_code/DESIGN.md) at a similar storage budget. |
| Does it use distant evidence? | [Online trust](experiments/icml2027/vote_state/README.md) passed on ordinary 16K histories. Both packed 524K decisions failed. | [Compare contiguous and interleaved memory](experiments/icml2027/region_trust/DESIGN.md) on the same earlier development records. Require gains against recent-only history and exchanged openings. Test sensitivity to the three strongest pairs. |
| What is inexpensive with the model included? | [Removing prompt keys](experiments/icml2027/stream_keys/README.md) met all four short CPU cost limits but missed the quality criteria. The learned lexical path GL retained two more correct predictions on 528 forced positions. | Retain GL for measured cost and score it alongside each candidate. Separately report initialization, short continuation and total cost. Exclude claims about GPU cost and long generation from this CPU panel. |

The [working paper](paper/icml2027/main.pdf) covers the trained reader,
the 64-history comparisons and implementation costs. The
[evidence log](results/icml2027/DAY-2027-01-02.md) records results
and failed checks as they arrive. Reuse of the same documents limits
all follow-up conclusions. Replication on independent evidence is
required before promotion.

## Earlier decisions

**January 1 decision.** [Four readers](results/icml2027/cycle-four/README.md) completed 10B positions each through 524,288. At equal estimated optimizer cost the flat two-query model reduced 16K loss by 0.419%, below the 0.5% target. Its [one-read deployment](experiments/icml2027/first_read/TABLES.md) retained a 0.401% advantage over the independently trained one-query reader. All readers recovered all 40 planted facts beyond 262,144, leaving no margin to show a comparative gain on that test. The [opening intervention](experiments/icml2027/remote_endpoint/TABLES.md) did not demonstrate better language modeling from that distance. Keep confirmation and transfer closed.

The [predictive-state experiment](experiments/icml2027/state_loop/README.md) tests the predictive state with fixed conditioning. Compare a residual transition with a DDIM update at one and two steps using identical causal language targets. Treat the second query, state iteration, hierarchical writer and token diffusion as separate choices. Qualify per-width costs, optimizer state replay and training credit before another round. The [current development results](results/icml2027/LATEST.md) take precedence over the historical pilot table below.

**December 31 update.** [Round four](results/icml2027/DAY-2026-12-31.md) is active with seed 42 only. The main research question is whether linear attention with repeated predictive-state updates improves language likelihood and distant recall at low incremental cost.

**December 30 decision.** [Three development cycles](results/icml2027/cycle-three/README.md#four-extensions-at-2048-updates) are complete. Keep confirmation and scale transfer on hold. The milestone table below records the earlier pilot review.

[Full protocol](PLAN.md) · [Next training round](results/icml2027/NEXT-ROUND.md) · [December 29 digest](results/icml2027/DAY-2026-12-29.md) · [Verified screen results](results/icml2027/LATEST.md) · [Dated evidence](results/icml2027/STATUS.md) · [Working paper](paper/icml2027/main.pdf) · [Team roles](AGENTS.md)

## What has to be demonstrated

| Milestone | Evidence required to close it | Status at the December 30 review |
|---|---|---|
| Pilot and objective | Matched A/B controls, explicit evidence interventions, a recorded 16K decision and a chosen normalization | [Original pilot held at 16K](results/icml2027/phase-a/README.md#end-of-the-original-16k-curriculum). [All six objective runs](results/icml2027/objective/README.md) completed. |
| Screen and diagnose | Account for all 38 seed-42 arms, original release and charge, parameters, development scores, replay and hardware profiles | [38 verified](results/icml2027/LATEST.md), including all six objectives and 32 component runs. All 32 qualified. |
| Finalists | Extend at most four qualified arms to step 2,048. Compare first eligible cost crossings and equal positions, including saved optimizer state and serving cost. | The [full review](results/icml2027/qualification/shortlist-38.json) identifies S37, S27, S30 and S28. [Seventeen restart checks](experiments/icml2027/retention_review/README.md#optimizer-rehearsal) passed. [All four continuations](results/icml2027/finalists/README.md) entered the queue. All four have a [matched 768-step snapshot](results/icml2027/finalists/all-four-768.json). S27 and S28 have [cost checkpoints](results/icml2027/finalists/crossings-27-28.json). The pair for confirmation is open. |
| Confirm the 200M comparison | Three fresh pairs at seeds 42, 43 and 44, 10B positions each, with matched-cost and equal-position scores | Pending the reviewed [pair lock and evidence](experiments/icml2027/confirmation/README.md). Six runs require 60B positions. |
| Prove long-range behavior | Pass training safety and development checks at every length. Measure independent recovery with source distance strictly above 262,144 at 524,288. | No such claim yet. A [65K operator check](results/icml2027/qualification/MEMORY.md) had eight failures out of 33. Synthetic tensor shapes do not establish recall. |
| Transfer to about 1B parameters | After 200M confirmation, qualify both arms, run one fresh seed-45 pair for 10B positions each and replicate the comparison | [Transfer readiness](results/icml2027/qualification/README.md#can-the-transfer-pair-fit) requires measured rates and storage. The 20B transfer positions bring the full paired program to 80B. |
| Benchmark and report | Lock exports and scorers, run the multilingual language, reasoning and long-context panels, measure resource costs, replay the evidence and assemble an anonymous paper | [Benchmark registry](experiments/icml2027/benchmarks/README.md) has 20 metadata entries. The [base reference](experiments/icml2027/reference_audit/README.md) requires separate tokenizer encodings and local weight verification. [The draft](paper/icml2027/README.md) reports development evidence. External superiority and submission remain unapproved. |

## Earlier pilot decisions

1. All 38 arms reconciled successfully by December 30. Monitor the [next round](results/icml2027/NEXT-ROUND.md) and check the scheduler before each admission. Verify queued, running, starting and restarting allocations across the shared group. The [shared guard](experiments/icml2027/dispatch_guard/README.md) requires a fresh snapshot on conflicts.
2. [S21's controlled text comparison](results/icml2027/screens/S21-LOOP.md#ordinary-text) found no clear benefit from the second update at 16K. Keep projection alone as a control. The [S17 read-horizon comparison](results/icml2027/screens/READ-HORIZON.md) found a 0.003346 nat/token benefit from limiting the additive read at fixed full search. Test the cost on distant questions. The [S21 answer replay](results/icml2027/screens/S21-LOOP.md) isolated a projection benefit with no additional exact answers from either update. The [joint rule](results/icml2027/screens/JOINT.md) passed its direct generation check. Require two independent text runs before testing the [singleton fallback](experiments/icml2027/direct_live/DESIGN.md) by direct generation. Resolve the [numerical discrepancy](experiments/icml2027/frequency_audit/DESIGN.md) at both precisions and check the [flat autoregressive model](experiments/icml2027/ar_effect/DESIGN.md) at fixed weights. These development diagnostics leave the 38-arm roster unchanged.
3. Verify the four continuations against the approved payloads and reconcile each charge. Keep the [S24 seed result](results/icml2027/screens/STATE.md#does-aligning-the-sampling-seed-help-the-persistent-latent-model) separate from ranking, complete the context diagnostics and preserve the distinction between teacher-forced scoring and generated answers.
4. Apply the [registered ranking](experiments/icml2027/nomination/README.md), review [each continuation](experiments/icml2027/phase_c_intake/README.md) and freeze the looped and single-pass pair before opening confirmation. Scheduler downtime cannot be counted as a failed arm.

## Evidence behind the current choices

* [Sharing two historical pages](results/icml2027/screens/SHARED.md) and copying raw IDs raised linked recovery from 235/512 to 363/512 at 16K. The ordinary-text cost and reliance on regular formats motivated [selective copying](results/icml2027/screens/SIGNATURE.md). A separate [conservative rule](results/icml2027/screens/CALIBRATION.md) accepted zero of 16,384 linked proposals on a second training packet. Retire that rule.
* [Direct joint execution](results/icml2027/screens/JOINT.md#execution-and-limits) matched recorded decisions on all 752 queries. At 16K, the rule recovered 301/512 linked answers with a much smaller ordinary-text cost than copying on every query. Of the 66 gains over the lexical reader, 64 came from the same indirect lookup format. Net single-key recovery stayed at 4/40. Check unfamiliar layouts before treating this as a general solution.
* The [singleton fallback](results/icml2027/screens/DIRECT-MATCH.md) raised intact key recovery from 4 to 39 of 40 on the reused S17 sample, with zero correct after removal. Linked exact recovery stayed at 301 of 512. A [two-entry posting check](experiments/icml2027/posting_check/README.md) recovered 45 more valid singleton matches on generated cases. Keep this new check separate. It measures whether a matched phrase is unique, which does not establish whether it is the right answer.
* [Phrase postings](results/icml2027/screens/PHRASE-NATURAL.md) retained all 720 direct evidence pages in a synthetic interference test. Their effect on ordinary text was uncertain, and coverage of the next four IDs fell at both lengths. Keep the original postings.
* [One versus two trained state updates](results/icml2027/screens/STATE.md) showed lower causal loss with two at the same number of positions, with no clear linked-answer gain at the endpoint. Evaluate the cost of the extra computation separately. These findings do not demonstrate long-distance transfer or an advantage over the external reference.

## Advancement and claim rules

A full run follows 16,384 → 65,536 → 131,072 → 262,144 → 524,288 positions with the alignment update specified in [the schedule](PLAN.md#data-objective-and-gates). Require a finite hardware profile, reproducible restart, at least 14 of 20 correct regions and two net exact recoveries per language, and no more than 2% short-language regression. The 131K check is required before further advancement. Keep the earlier standalone 524K test stopped.

The primary matched-cost thresholds are a 0.5% relative improvement in causal loss and a five-percentage-point increase in net exact recovery. Require positive lower paired 95% bounds, at least two jointly positive seeds, 70% region recall, 20% net exact in each language and positive independent far-distance evidence. Keep the [uncertainty limits](experiments/icml2027/confirmation/README.md) explicit. With three pairs the secondary exact sign-flip tests cannot reach 0.05. Report all registered outcomes including those that miss a target.

Use the [independent training record](experiments/icml2027/benchmark_review/LINEAGE.md) for each benchmark roster. For 524K serving, the full-cache 1B controls require 144 GiB of persistent BF16 K/V for eight requests. A [four-device alternative](experiments/icml2027/replica_serving/README.md) passed small CPU checks. Report it separately if measured on hardware. Keep the one-device primary comparison intact.

Measure first-token latency, generation time and energy, memory and cost per correct answer at batch sizes 1 and 8. Require serving time at most 1.30 times the efficient control. Target a prefill scaling exponent at most 1.2. Report actual index work and archive storage. A single reused pair can still require extra posting probes.

## Resource and publication limits

The original work may commit at most **32 H100s**, counting queued and restarting jobs. A separate, temporary allocation covers [QR7](experiments/icml2027/qr7_account/README.md) only, up to 32 additional cards through January 3, 2027 at 01:16 UTC. Count these reservations once. The extra scope cannot be reused for other experiments. It changes neither the 7,500 H100-hour campaign ceiling nor any phase budget. Each original worker uses eight cards at priority 4. Continue with seed 42 only, 10B positions per staged run and at least 500 new credited optimizer H100-hours per training round. Exclude diagnostics, validation, idle time, failed attempts, earlier rounds and replay work from that minimum. Keep the full bill and all unexpired commitments in admission checks. Verify the live scheduler, receipts and available storage before each larger stage. Preserve research and recovery checkpoints.

Publish case-free results on `codex/laland-v2-icml2027` at milestones and in daily research digests. Keep training records with sensitive details, data, cases, credentials and checkpoints private. Independently verify each update against the remote tree. The [ICML call](https://icml.cc/Conferences/2027/CallForPapers) lists December 31 for suggested OpenReview account setup, January 14 for the abstract and final author list, and January 22 for the paper, all AoE. Defer the paper if confirmation, long-range evidence or transfer replication is missing. Submission requires a separate human decision.
