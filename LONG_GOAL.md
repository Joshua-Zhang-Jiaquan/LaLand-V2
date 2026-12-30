# LaLand-V2 long-term research goal

**Active through the four-week research window.** The target is to improve both language prediction and precise retrieval beyond 262,144 tokens while retaining the cost advantages of sparse and linear attention. Compare a repeated-state reader with the strongest eligible single-pass model. Keep the two-model hierarchy and token diffusion as testable options. A negative result is a valid conclusion. The eventual external target is [Qwen3.5-35B-A3B-Base](HL.md#locked-comparison) under a common, locked evaluation.

[Full protocol](PLAN.md) · [December 29 digest](results/icml2027/DAY-2026-12-29.md) · [Verified screen results](results/icml2027/LATEST.md) · [Dated evidence](results/icml2027/STATUS.md) · [Working paper](paper/icml2027/main.pdf) · [Team roles](AGENTS.md)

## What has to be demonstrated

| Milestone | Evidence required to close it | Status at the December 30 review |
|---|---|---|
| Pilot and objective | Matched A/B controls, explicit evidence interventions, a recorded 16K decision and a chosen normalization | [Original pilot held at 16K](results/icml2027/phase-a/README.md#end-of-the-original-16k-curriculum). [All six objective runs](results/icml2027/objective/README.md) completed. |
| Screen and diagnose | Account for all 38 seed-42 arms, original release and charge, parameters, development scores, replay and hardware profiles | [23 verified](results/icml2027/LATEST.md), including six objective arms. S33 has a local endpoint only. Fourteen more arms lack endpoints. |
| Finalists | Extend at most four qualified arms to step 2,048. Compare first eligible cost crossings and equal positions, including saved optimizer state and serving cost. | [Nomination](experiments/icml2027/nomination/README.md) waits for the full roster. [Seventeen restart checks](experiments/icml2027/retention_review/README.md#optimizer-rehearsal) passed. No finalist is locked. |
| Confirm the 200M comparison | Three fresh pairs at seeds 42, 43 and 44, 10B positions each, with matched-cost and equal-position scores | Pending the reviewed [pair lock and evidence](experiments/icml2027/confirmation/README.md). Six runs require 60B positions. |
| Prove long-range behavior | Pass training safety and development checks at every length. Measure independent recovery with source distance strictly above 262,144 at 524,288. | No such claim yet. A [65K operator check](results/icml2027/qualification/MEMORY.md) had eight failures out of 33. Synthetic tensor shapes do not establish recall. |
| Transfer to about 1B parameters | After 200M confirmation, qualify both arms, run one fresh seed-45 pair for 10B positions each and replicate the comparison | [Transfer readiness](results/icml2027/qualification/README.md#can-the-transfer-pair-fit) requires measured rates and storage. The 20B transfer positions bring the full paired program to 80B. |
| Benchmark and report | Lock exports and scorers, run the multilingual language, reasoning and long-context panels, measure resource costs, replay the evidence and assemble an anonymous paper | [Benchmark registry](experiments/icml2027/benchmarks/README.md) has 20 metadata entries. The [base reference](experiments/icml2027/reference_audit/README.md) requires separate tokenizer encodings and local weight verification. [The draft](paper/icml2027/README.md) reports development evidence. External superiority and submission remain unapproved. |

## Next decisions

1. Restore scheduler visibility and reconcile S33 before counting it or charging it twice. Verify queued, running, starting and restarting allocations across the shared group. The [shared guard](experiments/icml2027/dispatch_guard/README.md) requires a fresh snapshot on conflicts.
2. Finish [S21's controlled text comparison](experiments/icml2027/loop_effect/DESIGN.md) and the [S17 read-horizon comparison](experiments/icml2027/read_horizon/DESIGN.md). The [S21 answer replay](results/icml2027/screens/S21-LOOP.md) isolated a projection benefit with no additional exact answers from either update. Verify the [joint decision](results/icml2027/screens/JOINT.md) by direct generation and audit the [numerical discrepancy](experiments/icml2027/frequency_audit/DESIGN.md). These development diagnostics leave the 38-arm roster unchanged.
3. Finish S10–13, S15–16, S18–20 and S34–38. Reconcile each attempt and its actual charge. Complete the outstanding seed and context diagnostics and preserve the distinction between teacher-forced scoring and generated answers.
4. Apply the [registered ranking](experiments/icml2027/nomination/README.md), review [each continuation](experiments/icml2027/phase_c_intake/README.md) and freeze the looped and single-pass pair before opening confirmation. Scheduler downtime cannot be counted as a failed arm.

## Evidence behind the current choices

* [Sharing two historical pages](results/icml2027/screens/SHARED.md) and copying raw IDs raised linked recovery from 235/512 to 363/512 at 16K. The ordinary-text cost and reliance on regular formats motivated [selective copying](results/icml2027/screens/SIGNATURE.md). A separate [conservative rule](results/icml2027/screens/CALIBRATION.md) accepted zero of 16,384 linked proposals on a second training packet. Retire that rule.
* [Direct joint execution](results/icml2027/screens/JOINT.md#execution-and-limits) matched recorded decisions on all 752 queries. At 16K, the rule recovered 301/512 linked answers with a much smaller ordinary-text cost than copying on every query. Of the 66 gains over the lexical reader, 64 came from the same indirect lookup format. Net single-key recovery stayed at 4/40. Check unfamiliar layouts before treating this as a general solution.
* [Phrase postings](results/icml2027/screens/PHRASE-NATURAL.md) retained all 720 direct evidence pages in a synthetic interference test. Their effect on ordinary text was uncertain, and coverage of the next four IDs fell at both lengths. Keep the original postings.
* [One versus two trained state updates](results/icml2027/screens/STATE.md) showed lower causal loss with two at the same number of positions, with no clear linked-answer gain at the endpoint. Evaluate the cost of the extra computation separately. These findings do not demonstrate long-distance transfer or an advantage over the external reference.

## Advancement and claim rules

A full run follows 16,384 → 65,536 → 131,072 → 262,144 → 524,288 positions with the alignment update specified in [the schedule](PLAN.md#data-objective-and-gates). Require a finite hardware profile, reproducible restart, at least 14 of 20 correct regions and two net exact recoveries per language, and no more than 2% short-language regression. The 131K check is required before further advancement. Keep the earlier standalone 524K test stopped.

The primary matched-cost thresholds are a 0.5% relative improvement in causal loss and a five-percentage-point increase in net exact recovery. Require positive lower paired 95% bounds, at least two jointly positive seeds, 70% region recall, 20% net exact in each language and positive independent far-distance evidence. Keep the [uncertainty limits](experiments/icml2027/confirmation/README.md) explicit. With three pairs the secondary exact sign-flip tests cannot reach 0.05. Report all registered outcomes including those that miss a target.

Use the [independent training record](experiments/icml2027/benchmark_review/LINEAGE.md) for each benchmark roster. For 524K serving, the full-cache 1B controls require 144 GiB of persistent BF16 K/V for eight requests. A [four-device alternative](experiments/icml2027/replica_serving/README.md) passed small CPU checks. Report it separately if measured on hardware. Keep the one-device primary comparison intact.

Measure first-token latency, generation time and energy, memory and cost per correct answer at batch sizes 1 and 8. Require serving time at most 1.30 times the efficient control. Target a prefill scaling exponent at most 1.2. Report actual index work and archive storage. A single reused pair can still require extra posting probes.

## Resource and publication limits

Use at most **32 H100s including commitments already in the queue or restarting**. Each experiment uses one eight-card worker at priority 4. The 7,500 H100-hour ceiling includes diagnosis, screens, finalists, confirmation, transfer, evaluation and contingency. The published screen bill is only a subset of total spending. Recalculate feasibility from live receipts and available storage before larger stages. Preserve research and recovery checkpoints.

Publish case-free results on `codex/laland-v2-icml2027` at milestones and in daily research digests. Keep training records with sensitive details, data, cases, credentials and checkpoints private. Independently verify each update against the remote tree. The [ICML call](https://icml.cc/Conferences/2027/CallForPapers) lists December 31 for suggested OpenReview account setup, January 14 for the abstract and final author list, and January 22 for the paper, all AoE. Defer the paper if confirmation, long-range evidence or transfer replication is missing. Submission requires a separate human decision.
