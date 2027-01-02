# Round four training record

[Method and schedule](../../../experiments/icml2027/cycle_four/README.md) · [Previous results](../cycle-three/README.md)

Four matched 200M runs are registered with seed 42. Each targets 10B training positions through the five context lengths. The new two-read method corrects the first estimate with the evidence change under a second query. Short hardware checks establish runtime safety only. No method conclusion is eligible below 500 aggregate training H100-hours.

## December 31 · 16K hardware qualification

All four 120-update segments closed successfully with 62,914,560 credited positions each. The table measures optimizer throughput across updates 21–120 on eight H100s per model. Memory is the maximum observed board fraction across the full 120 updates. Billed hours include startup, validation, replay and storage.

| Reader | Positions per second | Peak board | Credited H100-hours | Billed H100-hours |
|---|---:|---:|---:|---:|
| F1 | 350,180 | 92.10% | 0.4090 | 0.7467 |
| F2 | 347,427 | 90.56% | 0.4117 | 0.7489 |
| H1 | 357,435 | 90.48% | 0.4012 | 0.6400 |
| H2 | 354,335 | 90.19% | 0.4044 | 0.6778 |

The host initially read a view that did not persist scheduler closures and incorrectly required every parameter to be trainable. The corrected verifier uses authenticated receipts and checks both the full count and the trainable subset. The worker release and checkpoint payloads remained unchanged. The campaign ledger closed this wave at 263.7956 H100-hours. Qualification contributed 1.6264 credited hours to this round.

All four continuations started toward update 8,834. The eight ranks of each job replayed updates 121 and 122 within the registered tolerances. The largest sampled difference was 1.53 × 10⁻⁶. These replays were numerically close and differed at the bit level. Each worker discarded 1,048,576 replay positions and credited the corresponding real updates once. The [predictive state audit](../../../experiments/icml2027/state_loop/README.md) separates the question of a second query from the question of a second learned state transition. Neither a method decision nor a scale transfer is available from this qualification.

## Update 2,048 · 1,073,741,824 positions per reader

The [paired development report](context-2048.json) covers 236 identical 256-token suffixes. All four payload digests matched the training receipts. We reproduced the [training-time estimates](../../../experiments/icml2027/efficiency_v4/README.md) independently. The round had accumulated **27.0872 credited H100-hours** through this checkpoint. These measurements compare the same amount of training data. They do not close the 500-hour decision gate.

| Reader | 4K NLL | 16K NLL | 16K bits per byte | Update H100-hours |
|---|---:|---:|---:|---:|
| F1 | 5.32312 | 5.32627 | 2.05905 | 6.79136 |
| F2 | 5.25709 | 5.25757 | 2.03249 | 6.87397 |
| H1 | 5.70178 | 5.70507 | 2.20549 | 6.67402 |
| H2 | 5.86959 | 5.88397 | 2.27465 | 6.74788 |

F2's 16K loss was 1.29% lower than F1's at 1.22% higher update time. The relative advantage was present at 4K too. The [paired difference](../../../experiments/icml2027/context_value/README.md) between those gains was 0.00266 nats per target [0.00080, 0.00461]. F2's own 16K loss was still 0.00048 higher than at 4K. H2's 16K loss was 0.17889 higher than H1's. The two-read overhead for H/L was 1.11%. Intervals resample documents within domains at one seed. No arm shows a reliable absolute reduction in text loss from the extra context here.

Additional development checks cover [non-copyable distant arithmetic](../../../experiments/icml2027/distant_sums/README.md), [incremental decoding](../../../experiments/icml2027/incremental_ar/README.md), [one-index retrieval](../../../experiments/icml2027/one_index/README.md) and [common Qwen text](../../../experiments/icml2027/shared_text/README.md). Their CPU and synthetic checks are separate from the training measurements. Cross-model bits-per-byte comparisons require the same strings. No external benchmark has been opened.

## Matched exposure and trainer time

Each row covers the same 236 development suffixes. The exposure rows are paired at the same update. The last row uses the first time each model crossed 24 trainer H100-hours, including evaluation and recovery. No score was used to choose those checkpoints. The largest overshoot was 0.58%, inside the 2% tolerance. These hours are a separate measure from the round's 500-hour optimizer minimum.

| Comparison | F1 NLL | F2 NLL | H1 NLL | H2 NLL | F2 relative reduction vs F1 |
|---|---:|---:|---:|---:|---:|
| [2,048 updates](context-2048.json) | 5.32627 | 5.25757 | 5.70507 | 5.88397 | 1.290% |
| [4,096 updates](context-4096.json) | 4.61570 | 4.57370 | 5.01369 | 5.10705 | 0.910% |
| [6,144 updates](context-6144.json) | 4.22376 | 4.20692 | 4.49981 | 4.59509 | 0.399% |
| [24 trainer hours](matched-24.json) | 4.20612 | 4.18693 | 4.45323 | 4.53529 | 0.456% |

At the [matched crossing](../../../experiments/icml2027/context_value/matched.py), F1, F2, H1 and H2 reached updates 6,630, 6,563, 6,760 and 6,697 respectively. The difference in F2 vs F1 gains between 16K and 4K was −0.00218 nats [−0.00649, +0.00120]. Each reader recovered 20/20 net answers in each language. A saturated repetition panel cannot show an additional five points of recovery. Continue the registered curriculum and the separate non-copy diagnostics. The round is still below its minimum.

## First stage complete

All four 16K runs reached update 8,834 and 4,631,290,880 positions each. Each passed the registered gate, including 20/20 regions and 20/20 net recoveries in each language. The [independent gate replay](../../../experiments/icml2027/cycle_four_audit/README.md) confirmed all four decisions and the original-panel anchor. All checkpoints were verified against their payload digests and receipts. The round reached 116.9887 credited hours and 128.9733 billed H100-hours. The whole campaign had charged 391.44 H100-hours at closure.

| Reader | 4K NLL | 16K NLL | 16K bits per byte | Update H100-hours | Billed H100-hours |
|---|---:|---:|---:|---:|---:|
| F1 | 4.01152 | 4.01690 | 1.55287 | 29.3778 | 32.6133 |
| F2 | 4.00415 | 4.01030 | 1.55032 | 29.6354 | 32.7178 |
| H1 | 4.19799 | 4.22118 | 1.63184 | 28.8694 | 31.6733 |
| H2 | 4.25840 | 4.27492 | 1.65262 | 29.1061 | 31.9689 |

The [matched development measurements](context-8834.json) show a 0.164% relative reduction for F2 vs F1. The absolute reduction was 0.00659 nats [−0.00228, +0.01528] across paired documents at seed 42. F2's own 16K loss was 0.00616 higher than at 4K. H2's 16K loss was 0.05374 higher than H1's. Repeated-span retrieval was saturated. These results support advancing to the next width under the safety and retention gate. They do not establish a benefit from longer context, feedback, or hierarchy.

## 65K qualification and interruption

At update 8,954 the four readers completed 20 warmups and 100 measured updates at 65,536 positions. Each reader had processed 4,757,120,000 positions over both widths. Each passed restore, replay and execution checks. The round reached 132.2453 credited optimizer H100-hours across the completed allocations. The campaign had billed 408.4444 hours at this boundary.

| Reader | 65K positions per second | Last logged update | Verified checkpoint | Updates since checkpoint |
|---|---:|---:|---:|---:|
| F1 | 74,396 | 9,854 | 9,728 | 126 |
| F2 | 74,570 | 9,833 | 9,728 | 105 |
| H1 | 72,398 | 9,818 | 9,728 | 90 |
| H2 | 71,983 | 9,808 | 9,728 | 80 |

The scheduler stopped all four workers at 09:28:21 UTC on December 31. All four nodes reported ready and the instance records showed container stops without a cause. None wrote a clean exit record. The ledger reconciled four stopped receipts, zero outstanding commitments, 112.5044 hours for those attempts and **520.9489 billed campaign H100-hours** across all rounds and diagnostics. No automatic resubmission followed.

The [interruption audit](../../../scripts/icml2027-cycle-four-interruption.py) verified every payload, model tensor, optimizer moment and all 237 Adam counters per model at 5,568,717,824 positions. The saved prefixes account for 230.8063 optimizer H100-hours, including the interrupted attempts. Their logged tails total 401 updates, 420,478,976 positions and 12.7616 hours of unsaved work. Preserve the tails for accounting and replay from the published common checkpoint. Keep the stopped allocations separate from the scientific spending floor. The [offline recovery check](../../../scripts/icml2027-cycle-four-resume.py) verified the separate copies and the frozen trainer's restart requirements. It has no submission path.

### Budget diagnosis and recovery check

Job-level events at 09:28:15 UTC identify the cause in all four cases. The scheduler terminated the jobs for insufficient funds. The member allocation was exhausted even though the project had a positive shared balance. The instance events alone had omitted this reason. The [read-only preview](../../../scripts/icml2027-cycle-four-recover.py) verified four closed receipts, archived optimizer states and the available headroom for four eight-card continuations to update 10,882. The maximum reservation would be 256 H100-hours. The preview created no requests. A billing change requires authorization.

The [host review](../../../experiments/icml2027/cycle_four/review.py) keeps the full charge for the interrupted workers. For the 500-hour minimum it excludes the 98.5611 hours of saved updates from those workers as well as the discarded tails. A resumed allocation must preserve the verified prefix, archive the tail and replay two updates on eight ranks. The original training release remains unchanged.

### What did the second correction do?

On the [frozen F2 model](mechanism-F2-8834.json) at update 8,834, the [CPU BF16 intervention](../../../scripts/icml2027-cycle-four-mechanism.py) held learned weights and retrieval fixed. Across 236 documents, causal suffix NLL was 4.010000 with the full reader and 4.009944 with both the second state correction and second pointer correction removed. The estimated relative gain was −0.00140% with a paired 95% interval of [−0.00520%, +0.00243%]. The interval includes zero. Removing the pointer also left the isolated state effect unresolved.

Both configurations recovered all 40 repeated spans. Disabling memory, the pointer or copy alignment separately yielded zero exact recoveries in each condition. All live exact-match outcomes agreed with the GPU records. These interventions measure dependence on components of one trained model. Training F1 and F2 separately can also change the rest of the model. A [fixed-read state transition](../../../experiments/icml2027/state_loop/README.md) will test the original loop hypothesis more directly.

The [H2 intervention](mechanism-H2-8834.json) is now complete. With the same 236 documents, H2 scored 4.274901 nats live and 4.274794 with both corrections disabled. The estimated relative gain from the two corrections was −0.00251% [−0.00613%, +0.00109%]. Using the full pointer lowered loss by 5.491% [4.585%, 6.500%] relative to disabling copying. All four combinations of state and bias recovered 40 of 40 intact values. Removing memory, the pointer or alignment independently reduced exact recovery to zero. The live answers agreed with the GPU records.

The [full comparison](../../../experiments/icml2027/cycle_four_findings/MECHANISM.md) separates the copy head from its small second bias correction. For H2, adding the bias alone increased relative loss by about 0.00003%. The nominal interval excludes zero, with no correction for multiple comparisons. This tiny estimate provides no useful case for a change in the active training schedule. A replay from all 276 authenticated rows reproduced the same output. An independent bootstrap using resampling counts agreed on all 108 estimates and interval limits within 9 × 10⁻¹⁶.

### Continuing a verified recovery

The [continuation supervisor](../../../scripts/icml2027-cycle-four-continue.py) requires a complete wave of four fifth-attempt receipts bound to the reviewed recovery ticket. It defaults to monitoring. Advancement requires an explicit registered endpoint and successful development checks at each intervening boundary. It keeps the original resource shape, counts the mixed-project ledger under the existing dispatch lock and verifies membership and positive project and member balances before each new submission. No jobs are created by the offline tests or by module import.

## December 31 · 65K recovery queued

At 10:26:40 UTC the scheduler owner verified that F1, F2, H1 and H2 were queued on the authorized alternative project. Each fifth attempt requests one eight-card H100 SXM 80 GB node at priority 4. Together the four requests commit all 32 research GPUs. The scheduler owner retains sole responsibility for dispatch and monitoring.

The publication check independently matched four distinct creation receipts to the requests, the frozen worker source, the archived update 9,728 cursors and the mirrored manifests. Commitments immediately before each submission were 0, 8, 16 and 24 cards. The seed, optimizer schedule and 10B-position target per model are unchanged. The next endpoint is update 10,882 at 6,778,774,528 training positions per model.

The four eight-hour limits reserve up to 256 H100-hours. This raises the screening total charged or reserved from 422.7489 to 678.7489 of 900 H100-hours. Campaign charges and reservations together reach 776.9489 of 7,500 H100-hours. Queueing contributes zero optimizer hours. The round remains at 132.2453 verified hours toward the 500-hour floor. Restart replay and the 65K development gate are pending.

## December 31 · 65K training resumed

At 13:14 UTC the scheduler owner reported all four readers running on 32 H100s. The [recovery audit](../../../experiments/icml2027/restart_audit/RECOVERY.md) covers 64 rank-level replay checks. F1, F2 and H1 had each saved update 10,240. H2 had saved 9,856. These 1,664 additional saved updates took 52.4883 optimizer H100-hours. Credit toward the round minimum awaits allocation closure and review.

On the same 256 development suffixes at update 10,240, F2 scored 3.81143 nats per token and F1 scored 3.82452 with 16K input. F2's advantage was 0.01309 [0.00584, 0.02036]. The extra improvement from 4K to 16K for F2 relative to F1 was 0.00043 [−0.00134, 0.00227]. The second interval includes zero. The 65K training width differs from the 16K input used for these scores.

The [evidence overview](../../../experiments/icml2027/cycle_four_findings/README.md) separates trained-reader effects from lexical copying. A longer lookup cache helped on continuous training histories, while the packed development comparison remained inconclusive. The scheduled 65K gate and supplemental 131K check remain pending.

## December 31 · The first three 65K decisions

At 15:56 UTC, three readers had passed their 65K development boundary and supplemental 131K probe. Each finished the stage at 6,778,774,528 training positions. Checks on the saved weights, earlier reference panels and terminal receipts preceded each new request. H2 remained at 65K. It is excluded from this endpoint comparison until it reaches the same step.

| Reader | Ordinary 16K NLL at step 10,882 | English region / net | Chinese region / net | Next allocation |
|---|---:|---:|---:|---|
| F1 | 3.80475 | 20 / +20 | 20 / +20 | 131K qualification |
| F2 | 3.78672 | 20 / +20 | 20 / +20 | 131K qualification |
| H1 | 3.94615 | 20 / +20 | 20 / +20 | 131K qualification |

Both retrieval checks gave the same counts. Net subtracts exact matches after removing the target. The distances vary within each panel. The [decision margins](../../../experiments/icml2027/gate_margins/DECISIONS.md) establish eligibility to continue. They cannot establish that distant prose improves prediction.

The [matched four-reader comparison](../../../experiments/icml2027/cycle_four_findings/EVIDENCE.md) and the [checkpoint inventory](../../../experiments/icml2027/restart_audit/CONTINUATION.md) use common development documents. In a later two-reader comparison at 10,880, F2 led F1 by 0.01749 nats per target [0.01054, 0.02453]. The extra advantage when going from 4K to 16K was 0.00093 [−0.00075, 0.00260]. That interval spans zero. The [continuous-prefix test](../../../experiments/icml2027/source_131/DESIGN.md) independently checks whether replacing only text farther than 65,536 positions hurts prediction. Its main endpoint is step 11,394.

At the earlier 8,954 checkpoint, H2 answered 35 of 40 revised-key questions correctly, versus 24 for F2. The [chronology study](../../../experiments/icml2027/order_65/README.md) found that forcing the newer page first after cue selection did not meet the prespecified threshold. Use the two readers as separate controls for ordinary language loss and revision accuracy.

### Capacity and credit

The [closed-work ledger](../../../experiments/icml2027/stage_account/TABLES.md) counts 241.0930 eligible training H100-hours. It excludes 98.5611 saved optimizer hours from the interrupted attempts. The scheduler charged 3.1667 H100-hours for [five additional diagnostics](../../../experiments/icml2027/commitment_review/README.md) that led to a shared reservation overrun. All five were closed before the first 131K submission. F1, F2 and H1 each received their next 8-card request after the full accounting check showed 24 outstanding cards.

The [131K cost scenarios](../../../experiments/icml2027/width_forecast/README.md) leave uncertainty about the remaining phase budget. Measure the full qualification before estimating sustained performance. A [separate CPU inference experiment](../../../experiments/icml2027/reader_cast/TABLES.md) found lower cost after the first prediction with request-local BF16 weights. This tells us nothing about H100 training speed.

## December 31 · Completed 65K stage

At **6,778,774,528 positions per reader** all four 200.7M models passed the [stage decision and supplemental probe](../../../experiments/icml2027/gate_margins/DECISIONS.md). The models still differ sharply across tasks. The [four-reader table](../../../experiments/icml2027/stage_65/TABLES.md) reconciles three development panels and the [full comparison](../../../experiments/icml2027/stage_65/README.md) explains the evidence limits.

| Question | Observed result | Next comparison |
|---|---|---|
| Does F2 predict text better than F1? | On 256 documents, 16K loss was 3.78672 vs 3.80475. At the [primary time match](../../../experiments/icml2027/cost_language/README.md), the estimated benefit was 0.01492 nats. The later observed control interval covered zero. | Keep both and use the [131K cost protocol](../../../experiments/icml2027/wide_clock/DESIGN.md). |
| Did longer context help at 65K? | [F2's penalty](../../../experiments/icml2027/within_width/evidence/step-10882.json) declined on 28 of 40 constructed histories. The full input still cost 0.02167 nats more than its final 4K. | Compare swaps within continuous histories and the matched step-11,394 checkpoint. |
| Who keeps revised facts? | H1 picked the latest value in 35 of 40 cases, H2 in 33, F2 in 25 and F1 in 23. All answered every intact lookup correctly. | Preserve the hierarchy as a revision control. |
| Is the external target close? | On the [same 16 texts](../../../experiments/icml2027/shared_stages/evidence/all-10882.json) Qwen3.5-4B used 0.56448 bits per target byte. F2 used 1.34122. | Retain an identical cache policy on both models and expand evidence before drawing wider conclusions. |

### Separate neural history from sparse history

Adding a cache to 65K F2 gave a large total improvement on the [36-pair training diagnostic](../../../experiments/icml2027/cache_131/README.md). The incremental gain from using evidence beyond 65,536 positions was uncertain. With the full posterior cache fixed, using 131K neural input gave higher loss than 65K on this baseline. The [registered comparison](../../../experiments/icml2027/cache_131/DESIGN.md) repeats the same calculation after 131K training. Keep these previously observed records out of model selection.

The [two-pointer CPU replay](../../../experiments/icml2027/compact_pointer/README.md) rebuilt 75 blocks instead of 416. Its reconstruction took 43.108 ms versus 104.509 ms in sums of per-history medians. We verified exact agreement on 36,864 mixed scores. No whole-model or H100 speedup is implied. The active training code stayed unchanged.

### Progress into 131K

All continuations use the reviewed seed, data order, 10B-position endpoint, priority 4 and eight H100s per job. As of 17:37 UTC, F1, F2 and H1 are running and H2 is queued. The [verified training clock](../../../experiments/icml2027/stage_account/TABLES.md) credited 307.7431 of 500 H100-hours from closed work. The [first flat pair observation](../../../experiments/icml2027/wide_language/TABLES.md) at 7.043B positions favors F2 at 16K. Evidence of effective use of much older content remains unresolved.

## December 31 · First three flat comparisons during 131K training

At update 11,136 the [two-query reader](../../../experiments/icml2027/wide_language/README.md) led the single-query reader by 0.01423 nats per target [0.00724, 0.02123] on 16K text. Its relative gain of 0.378% falls below the 0.5% target at this observation. The 95% interval covers that target. Neither the absolute difference nor the relative estimate measures the contribution of distant evidence.

A [continuous 65K comparison](../../../experiments/icml2027/source_65/ENDPOINTS.md) using the same 110 training histories at updates 8,954 and 10,882 found that F2 retained a similar absolute advantage as training progressed. On the later checkpoint, exchanging everything before the last 4K hurt prediction by 0.03854 nats. Extending from 16K to 65K did not reliably lower loss. A wrong history can hurt even if keeping more correct history offers little improvement.

The [two-length predictor](../../../experiments/icml2027/dual_history/README.md) tackles a related problem for a single external cache. The reader scores both lengths from the same lookup and can recover from misleading long matches as it observes more text. The loss bound is per episode. Mean gains at step 10,882 over a fixed blend remain uncertain. All measurements at step 11,394 remain pending for this snapshot.

## December 31 · All four readers at step 11,002

Each reader reached **7,030,432,768 training positions**. We verified the four full checkpoint payloads. The [paired window summaries](../../../experiments/icml2027/window_gain/SUMMARY.md) compare identical targets at two lengths on each frozen model. Each row reports mean loss in nats per target. The 16K column uses ordinary text. The 131K and 4K columns use the same 40 constructed histories and the same final 256 tokens per history.

| Reader | Ordinary 16K | Constructed 131K | Constructed 4K minus 131K [95%] | Latest / stale out of 40 |
|---|---:|---:|---|---:|
| F1 | 3.79369 | 4.60544 | −0.02410 [−0.03624, −0.01299] | 19 / 20 |
| F2 | 3.77416 | 4.57575 | −0.02279 [−0.03694, −0.01048] | 24 / 16 |
| H1 | 3.93817 | 4.83026 | −0.04069 [−0.05958, −0.02299] | 29 / 11 |
| H2 | 4.01997 | 4.89676 | −0.03804 [−0.05322, −0.02414] | 35 / 5 |

**F2 has the lowest loss, yet all four readers pay a penalty for the full constructed context.** F2 has a 0.02969 [0.01194, 0.04840] advantage over F1 at 131K. The difference between their gains from adding the longer prefix is only +0.00131 [−0.00305, +0.00560]. On ordinary text H2 trails H1 by 0.08180 [0.06880, 0.09463]. H2 leads revised recall. F1 gave one response matching neither fact. Each reader recovers all 40 original facts and none after removal. The shortest gap is 6,988 positions. This result cannot establish retrieval at a distance of 131K.

The [hardware results](../../../experiments/icml2027/width_activity/TABLES.md) cover 99 post-warmup updates per reader after excluding evaluation. Eight-card speeds are from 100 timed updates. The [restart checks](../../../experiments/icml2027/width_trace/TABLES.md) show zero scalar change and a largest sampled discrepancy of 1.86 × 10⁻⁹. All four continuations were admitted to step 11,394. The end-of-stage decision remains open.

| Reader | Positions/s | Mean GiB per card | Periodic activity | Activity at update end |
|---|---:|---:|---:|---:|
| F1 | 59,543 | 8.23 | 46.92% | 90.32% |
| F2 | 59,068 | 8.31 | 46.43% | 91.40% |
| H1 | 58,386 | 8.31 | 45.29% | 90.23% |
| H2 | 57,314 | 8.34 | 45.10% | 90.44% |

The [new student implementation](../../../experiments/icml2027/state_speed/README.md) matched two distributed CPU replays of each of P1, P2, D1 and D2. It leaves the running readers untouched. Profile it on hardware only after confirming enough [phase capacity](../../../experiments/icml2027/state_cost/TABLES.md). A reduction in counted operations on a small CPU example cannot serve as a measured H100 speedup.

## December 31 · Ordinary language at 11,264

At equal positions F2's advantage over F1 was 0.01736 nats per target. The relative change was 0.463% with a pointwise 95% interval from 0.279% to 0.644%. The [six-checkpoint analysis](../../../experiments/icml2027/wide_language/MARGIN.md) remains incomplete. The difference in benefits from extending the prefix from 4K to 16K still spans zero.

At the end of 65K training an [inference comparison](../../../experiments/icml2027/read_tradeoff/README.md) held both the learned F2 parameters and the external 65K index fixed. One query with 16K neural input gave 3.15282 nats per target. Two queries with 65K input gave 3.15586. The paired difference was −0.00304 [−0.00658, +0.00062]. These are training histories. The result leaves both the ranking and the cost on H100 open. It also addresses a different question from training F1 and F2 separately.

In the separate [131K sparse history comparison](../../../experiments/icml2027/guard_replay/README.md), the 65K neural predictor retained an average gain over buffered history with a quarter-bit limit on cumulative harm. At the same budget the full-only alternative performed better than the split by 0.000183 nats per target. The later comparison is fixed at step 11,394. Training eligibility remains unchanged.

## December 31 · First 131K completion

F1 completed step 11,394 at **7,852,516,352 training positions**. Its ordinary 16K development loss fell from 3.79369 at 11,002 to 3.74246 at 11,394. The same targets with 4K input scored 3.74273 at the endpoint. The near tie requires a paired analysis. A change in a single reader over training cannot identify an effect of the second query.

[The checkpoint receipt](../../../experiments/icml2027/boundary_snapshot/evidence/F1-11394.json) matched two reconstructions. Its [training decision](../../../experiments/icml2027/gate_margins/DECISIONS.md) includes 20 of 20 region hits and 20 net recoveries in each of English and Chinese. The minimum gap was 6,988 positions. This gate permits the next width check. It does not show retrieval at the maximum length.

The last 392 updates averaged 59,963 positions/s across eight H100s. End-of-update samples averaged 88.42% busy. The periodic monitor recorded **46.11% busy and 8.14 GiB in use per GPU**. End-of-update readings would substantially overstate activity. [Both restart and trace checks](../../../experiments/icml2027/width_trace/TABLES.md) passed their numerical tolerances.

## December 31 · Flat readers after 131K training

F2 passed [step 11,394](../../../experiments/icml2027/boundary_snapshot/evidence/F2-11394.json) with the same 7,852,516,352 training positions as F1. Its gate also recorded 20 of 20 region hits and 20 net recoveries in each language with a shortest gap of 6,988 positions. Both readers entered 262K qualification.

**F2 leads on ordinary development loss.** On 256 common documents F2 scored 3.72807 nats per target and F1 scored 3.74246 at 16K. The reduction was 0.3845% with a simultaneous 95% band of 0.1633% to 0.6057%. All [six matched steps](../../../experiments/icml2027/wide_language/margin-11394.md) had positive lower bounds. No lower bound exceeded the 0.5% target. Going from 4K to 16K added 0.000410 nats of benefit to F2 relative to F1 [−0.002123, +0.002942]. This separate band included zero at all six steps. Both comparisons reuse a single training seed.

![Ordinary development loss and additional context gain](../../../experiments/icml2027/wide_language/margin-11394.svg)

**The absolute gap remains large.** The [separate shared-text comparison](../../../experiments/icml2027/shared_stages/TRAJECTORY.md) used identical 4K windows for F2 and Qwen3.5-4B. The native gap fell from 0.79135 at 9,728 to 0.74368 bits per target byte at 11,394. Qwen remained ahead on all 16 texts. The F2 pointer helped on every text. With an online cache available to both models Qwen led by 0.61097 bits per target byte.

F2 averaged 58,420 positions/s across the last 392 updates versus F1's 59,963. The periodic monitor measured 45.94% busy and 8.18 GiB per GPU for F2. These measurements cover the end of 131K training. The 262K profiles and their costs are separate.

## December 31 · Two continuous sources before 262K training

The [earlier reading](../../../experiments/icml2027/source_262/TABLES.md) covers the only two eligible long training sources in the audited packet. Each contributes four overlapping windows and 1,024 scored tokens. With the pointer active, F2 lost 0.002510 and 0.002139 nats per target by extending 262,144 tokens to 266,240. Exchanging the remote opening with text from the other domain slightly improved predictions on both. Disabling F2's second query on the full view also improved both, by 0.001228 and 0.000609 nats. The native model missed both directional tests on each source.

These are small CPU BF16 differences with a cross-domain donor. The primary comparison uses the same texts and thresholds after the 262K stage, at step 11,650. These training examples cannot establish a population effect, qualify a run or select a model.

## December 31 · H1 completes 131K training

The [step 11,394 checkpoint](../../../experiments/icml2027/boundary_snapshot/evidence/H1-11394.json) and its development record were reconstructed twice. H1 scored 3.88086 nats per target on the ordinary 16K panel, behind F1 at 3.74246 and F2 at 3.72807. H1's 4K loss was 3.87305. All three readers had processed 7,852,516,352 training positions. The matched four-way comparison awaits H2.

H1 passed the [development checks](../../../experiments/icml2027/gate_margins/DECISIONS.md) with 20 region hits and 20 net recoveries per language. The smallest distance was 6,988. Across 392 updates on eight cards H1 trained at 57,607 positions/s. The periodic monitor measured 45.30% activity and 8.22 GiB of memory per device. Sampling only at the end of each update yielded 90.96% activity. The full periodic record is the more useful estimate of sustained usage.

The eight-card H1 continuation passed admission review and started 262K qualification. Its 300-minute reservation covers the next 120 updates. At 21:20 UTC, F1, F2 and H1 were in 262K qualification and H2 was still at 131K. Combined commitments remained at 32 cards.

## December 31 · Separating the cost of history and a second read

F2 can update the exact continuation index across the full prompt while feeding a shorter recent prefix to its neural layers. We compared one and two reads at both neural lengths. The index saw all 130,816 visible positions in each case.

| Measurement | Shorter prefix, one read | Full prefix, two reads | What the comparison covers |
|---|---:|---:|---|
| [Loss, step 10,882](../../../experiments/icml2027/read_cost_131/README.md) | 3.169909 | 3.174273 | Nats per forced target on 36 reciprocal pairs, training sources |
| [Prefill, step 11,394](../../../experiments/icml2027/read_time_131/TABLES.md) | 2.325 s | 4.588 s | Median process CPU time on generated IDs |
| [Through 64 predictions, step 11,394](../../../experiments/icml2027/read_time_131/TABLES.md) | 20.107 s | 21.411 s | Same CPU timing test, including prefill |

The shorter path saved most of its time before the first prediction. The paired median reduction was 6.1% over the whole request. Removing query two alone did not consistently save time. The timing and loss tests use different inputs and checkpoints. They do not establish a joint quality and speed advantage. The [protocol and execution notes](../../../experiments/icml2027/read_time_131/README.md) document the rejected warmup, host interruption and verification of all completed measurements.

## December 31 · Does the trained reader benefit from 131K?

At step 11,394, F2's corrected linear state retained information from more than 65,536 positions away. The measured gain disappeared into the uncertainty of the full reader. All comparisons below use 18,432 forced targets in 36 reciprocal pairs of continuous histories. These later training examples are imbalanced, with 33 math pairs and three English pairs.

| Intervention | Loss reduction in nats per target | Paired 95% interval |
|---|---:|---:|
| Double the neural input from 65K to 131K | −0.001665 | [−0.007074, +0.004158] |
| Restore the correct distant text at 131K | +0.002575 | [−0.003084, +0.008913] |
| Restore that text while fixing pages and disabling copying | +0.003688 | [+0.001208, +0.006215] |
| Activate the second query at 131K | +0.000083 | [−0.000188, +0.000368] |
| Add the entire exact continuation index to the 65K reader | +0.381961 | [+0.264465, +0.520084] |
| Extend only the index beyond 65,536 positions | +0.004503 | [−0.002249, +0.012710] |

With both linear paths disabled in the fixed-page control, all decoder inputs and losses matched exactly. See the [source exchange](../../../experiments/icml2027/source_131/README.md), [index controls](../../../experiments/icml2027/cache_131/README.md) and [history decision](../../../experiments/icml2027/history_choice/README.md). These measurements cannot establish an effective 131K context window. The full index and shorter neural history remain an engineering hypothesis.

![Loss and time changes for shorter neural history and one fewer query](../../../experiments/icml2027/read_cost_131/comparison.svg)

[Full table](../../../experiments/icml2027/read_cost_131/TABLES.md). Language loss and CPU timing come from different inputs. Timing includes prefill and 64 forced decisions on generated IDs. Neither analysis measures H100 inference.

## December 31 · Average gains hide small losses on most histories

The [single exact-index comparison](../../../experiments/icml2027/cache_131/README.md) left the advantage of extra distance uncertain. We also tested a predictor that kept most of its initial probability on the buffered index. Each subsequent prediction updated the mixture using the tokens already observed. At the registered primary snapshot the [guarded mixture](../../../experiments/icml2027/guard_replay/README.md) had a positive mean gain over the buffered predictor and a positive exchange penalty. Splitting its small distant allowance between two matching rules did not help against the simpler equal-budget control.

| 65K neural reader, exact index up to 131K | Mean gain over buffer | Histories worse out of 72 | Mean harm |
|---|---:|---:|---:|
| Half the probability initially on full history | +0.007649 | 46 | 0.001025 |
| Half on strictly longer matches | +0.004668 | 24 | 0.000454 |
| Quarter-bit budget on full history | +0.007751 | 46 | 0.000270 |
| Quarter-bit budget on strictly longer matches | +0.004560 | 24 | 0.000123 |
| Quarter-bit budget split equally | +0.007561 | 44 | 0.000182 |

Gains and harm use nats per target. Harm averages the positive part of the increase in each history's mean NLL. The budget limits cumulative excess loss against the buffered predictor over a sequence. The [concentration report](../../../experiments/icml2027/guard_risk/README.md) finds that the largest three pairs account for 71.7% of positive pair gains under the split policy. All five comparisons reuse the same 33 math and three English pairs. This is evidence of a tradeoff on a training sample. It cannot qualify a recipe, an effective context length or a benchmark claim.

## December 31 · Interim 131K training costs

At 7,579,886,592 positions each, the ordinary 16K scores were 3.74873 for F1, 3.73137 for F2, 3.88915 for H1 and 3.97731 for H2. These are development observations on the same 256 documents. They bracket an earlier comparison in training time.

At 7,311,451,136 positions, F2 used 1.13% more optimizer time than F1. The [interpolated lead](../../../experiments/icml2027/wide_clock/README.md) of 0.01215 nats fell between observed differences of +0.01423 and −0.00202. The evidence for an additional F2 benefit when extending input from 4K to 16K remains unresolved. H2 used 1.78% more time than H1 and had higher 16K loss than both observed controls. Its larger estimated 4K-to-16K gain did not close that deficit. Neither comparison measures use of the full training context.

## December 31 · Faster inference with the same historical predictions

On the training checkpoint at step 11,394, a fresh [prepared BF16 reader](../../../experiments/icml2027/prepared_incremental/README.md) reduced the median one-thread CPU request from 14.877 to 10.929 seconds with the original decoder. The prompt had 130,816 generated IDs. All 64 following decisions were forced after computing each greedy choice. Converting the tied table once at setup removed 64 explicit conversions. The replica added 382.96 MiB of tensor payload to the FP32 source. The native cache also takes memory.

Changing the local attention shape saved more work but changed 58 of 64 logit vectors and one greedy decision on the input with no lexical matches. The [four shape controls](../../../experiments/icml2027/attention_numerics/TABLES.md) identified an implementation with no observed prediction differences across the two inputs. It restores the 32 query rows and 80 key columns inside attention while leaving all four body projections incremental. The two studies use independent timings, and the numerical trace measures no speed.

The [new measurement](../../../experiments/icml2027/aligned_time/TABLES.md) timed all four paths again in one process. The two alternatives below preserve the full query and key axes in attention. All used both evidence queries and the same complete sparse index.

| Reader | Median process CPU seconds, one request | Median elapsed seconds |
| --- | ---: | ---: |
| Native weight cache, historical decoder | 14.238 | 14.287 |
| Native weight cache, incremental projections | 13.889 | 14.015 |
| Prepared weights, historical decoder | 10.874 | 11.224 |
| Prepared weights, incremental projections | 10.143 | 10.370 |

Preparing the replica once provided the larger saving. On the prepared reader, the four original to incremental CPU ratios were 1.061, 1.060, 1.067 and 1.078. No trace differences appeared on either forced case. In two further runs both the first and last path above generated 64 tokens from the same prompts without forcing. All decisions agreed. The next question is how much the shorter [neural history](../../../experiments/icml2027/read_cost_131/README.md) saves under these same numerical checks. Continue using the original decoder for scoring.

## December 31 · First 262K profile

F1 reached [step 11,514](../../../experiments/icml2027/boundary_snapshot/evidence/F1-11514.json) at 8,355,832,832 positions. Two independent checkpoint reads agreed. The [replay checks](../../../experiments/icml2027/width_trace/TABLES.md) across eight ranks passed for two restart updates and one traced update. F1 entered the continuation to 11,650 with the same recipe.

| F1 after warmup | 65,536 | 131,072 | 262,144 |
| --- | ---: | ---: | ---: |
| Positions/s over eight H100s | 74,396 | 59,543 | 59,591 |
| Mean card activity in periodic samples | 47.96% | 46.92% | 46.59% |
| Activity at update end | 90.62% | 90.32% | 85.78% |
| Mean memory per card, GiB | 8.17 | 8.23 | 8.44 |
| Matrix operations per position relative to 65K | 1.000 | 1.19522 | 1.19520 |

The [profile throughput](../../../experiments/icml2027/width_activity/TABLES.md) stayed within 0.1% of the 131K reading when the training length doubled. One traced update at each length showed almost unchanged matrix work per position. These results concern one matched worker at two lengths. They do not establish asymptotic cost or efficiency at 524K.

The 262K activity measurements covered all 99 eligible updates. Two updates had gaps longer than three seconds. The endpoint overstated periodic activity by 39.18 percentage points. The board peak was 8.51 GiB per GPU. Both periodic activity and memory remain far below the utilization target.

F1's ordinary language NLL was 3.71614 at 16K and 3.71723 at 4K. The 262K figure refers to training length. The next matched comparison needs the other three readers at the same number of positions.

## December 31 · All four readers finish 131K training

At 7,852,516,352 positions, all four readers passed the bilingual [training criteria](../../../experiments/icml2027/gate_margins/DECISIONS.md). On exact retrieval each reader answered 40 of 40 intact prompts and zero after removal. With an unrelated key changed, H2 missed one and the others recovered all 40. Revision accuracy and prediction loss favor different readers.

| Reader | Ordinary 16K NLL | Constructed 131K NLL | 4K minus 131K NLL | Latest / stale | Shared 4K bits per target byte |
|---|---:|---:|---:|---:|---:|
| F1 | 3.74246 | 4.58931 | −0.02353 | 20 / 20 | 1.30413 |
| F2 | 3.72807 | 4.56422 | −0.02241 | 26 / 14 | 1.30816 |
| H1 | 3.88086 | 4.79632 | −0.04117 | 33 / 7 | 1.34800 |
| H2 | 3.96754 | 4.87760 | −0.03986 | 34 / 6 | 1.38314 |

The [long-window report](../../../experiments/icml2027/window_gain/SUMMARY.md) covers 40 constructed histories, 40 separate controlled retrievals and 256 ordinary development texts. All four readers had lower loss with the 4K crop of the constructed histories. At the same fixed 131K length, [F2's gain from longer input](../../../experiments/icml2027/fixed_131/TABLES.md) changed by +0.00025 during the entire 131K stage. The change beyond F1 was −0.00016 [−0.01166, 0.01134] in the joint band. The results do not establish a training benefit for distant context.

**What did the second query buy?** At step 11,264, the registered [ordinary comparison](../../../experiments/icml2027/wide_clock/README.md) estimated 0.01646 nats lower loss for F2 at equal optimizer time. The estimate was positive even at both observed F1 controls. At the stage endpoint, [matching to the cheaper endpoint](../../../experiments/icml2027/terminal_cost/TABLES.md) estimated a 0.3594% reduction [0.1709%, 0.5397%]. The lower bound falls short of the 0.5% target. H2 trailed H1 by 2.285% at matched estimated cost. All four readers stayed behind [Qwen3.5-4B](../../../experiments/icml2027/shared_stages/README.md) at 0.56448 bits per target byte on all 16 shared 4K texts.

## December 31 · Flat readers at the first 262K profile

At 8,355,832,832 positions, F2 scored 3.70007 against 3.71614 for F1 on the [ordinary 16K panel](../../../experiments/icml2027/wide_language/TABLES.md). The reduction was 0.01607 nats [0.00920, 0.02288]. The extra advantage of increasing the evaluation length from 4K to 16K was +0.00016 [−0.00171, 0.00195]. This does not measure 262K language quality.

F2 sustained [58,788 positions/s](../../../experiments/icml2027/width_activity/TABLES.md) across 100 measured updates on eight cards. Periodic device activity averaged 46.31% over all 99 eligible intervals, compared with 84.63% at their endpoints. Mean memory use was 8.44 GiB per card. These values leave considerable room for optimization. The training recipe stayed fixed to preserve the comparison.

F2's first admission attempt encountered an API read failure during the preflight check. An independent query confirmed no new allocation or ledger entry. The reviewed continuation was submitted once. Its two replayed updates passed 16 rank checks with no scalar discrepancy and a maximum sampled difference of 4.66 × 10⁻¹⁰. H2 started its own 120-update 262K qualification. The [closed training account](../../../experiments/icml2027/stage_account/TABLES.md) at this point was 480.9067 eligible hours. This excludes open jobs and 98.5611 hours of saved work from interrupted allocations.

## December 31 · Training credit exceeds 500 hours

H1 completed its first 120 updates at 262,144 positions per sequence. Its throughput after 20 warmups was [57,657 positions/s](../../../experiments/icml2027/width_activity/TABLES.md), with 45.23% periodic activity and 8.47 GiB mean memory per card. The most recent [trace](../../../experiments/icml2027/width_trace/TABLES.md) covers 16 replay checks and eight instrumented checks. Neither showed scalar drift. At 8,355,832,832 training positions the [ordinary 16K loss](../../../experiments/icml2027/boundary_snapshot/evidence/H1-11514.json) was 3.85298. H2 remained in its profile, so a matched comparison between these two readers is pending.

The [accounting snapshot](../../../experiments/icml2027/stage_account/TABLES.md) reached **500.2938 qualifying H100-hours**. Each completed allocation contributes optimizer work once. The 98.5611 saved hours from interrupted attempts remain excluded from the minimum. The round still requires the registered 10B positions per model. Crossing this cost threshold provides no evidence by itself for predictive quality, long-context benefit or cost effectiveness.

Campaign charges reached 903.3800 H100-hours, with 152.2667 more reserved. This includes earlier research phases. The finalist phase had 70.8067 hours of room after reservations. Later admissions require a new account check. The [conditional estimates](../../../experiments/icml2027/state_admission/TABLES.md) still point to a tight budget for running all four proposed predictive-state students under the same phase allocation.

## January 1, 02:14 UTC · F1 starts 524K

F1 began its first 120 updates at 524,288 after step 11,650. F2, H1 and H2 were training toward 11,650. All four were active on eight H100s each. Check [device measurements](../../../experiments/icml2027/width_activity/TABLES.md) separately from update throughput. For example H2 at 262K averaged 45.21% busy in periodic readings and 83.28% in endpoint readings.

The [four-reader comparison](../DAY-2027-01-01.md#0214-utc--first-matched-262k-panel-and-f1-at-524k) stops at 11,514 for matched long scores. Closed allocations credit 540.75 training H100-hours. The [combined account](../../../experiments/icml2027/qr7_account/TABLES.md) leaves 4,842 hours, 15 minutes and 36 seconds after full holds. QR7 has a separate card allowance and shares campaign costs. Unrelated work on the project counts toward cash availability only.

## January 1, 02:36 UTC · Both flat readers at 524K

F2 completed the [262K interval](../../../experiments/icml2027/boundary_snapshot/TABLES.md) at 58,862 positions/s with 46.55% periodic device activity and 8.37 GiB mean use. The two gates passed. F1 and F2 have each written a 524K training checkpoint. H1 and H2 are still at 262K. The [closed account](../../../experiments/icml2027/stage_account/TABLES.md) credits 562.2867 H100-hours for updates. [Campaign room](../../../experiments/icml2027/qr7_account/TABLES.md) is 4,789 hours, 15 minutes and 52 seconds.

The latest [matched ordinary and context results](../DAY-2027-01-01.md#0236-utc--f2-passes-both-gates-and-starts-524k-training) keep equal-position language quality separate from long-context gains.

## January 1, 02:55 UTC · H1 follows both flat readers

H1 completed 136 more 262K updates at 58,250 positions/s with [45.78% periodic busy time and 8.39 GiB mean memory](../../../experiments/icml2027/boundary_snapshot/TABLES.md). Both continuation checks passed. F1, F2 and H1 were running toward 11,770, and H2 toward 11,650. The [campaign balance](../../../experiments/icml2027/qr7_account/TABLES.md) after all current reservations is 4,736 hours and 32 minutes. The [current development comparison](../DAY-2027-01-01.md#0255-utc--three-readers-at-524k-and-the-qwen-comparison) includes the common-text reference and the limit on selecting one context for a whole suffix.

## January 1, 03:20 UTC · Three verified starts at 524K

The first two H1 updates at 524K passed restart and execution checks. F1, F2 and H1 were at 11,674, 11,668 and 11,655 respectively. H2 was training at 262K. The [new sparse comparison](../../../experiments/icml2027/short_endpoint/README.md) requires the final F2 decision and an existing paired archive. [Rehearsal results](../DAY-2027-01-01.md#0320-utc--keeping-recent-evidence-while-using-a-longer-index) report both mean loss and the largest cost of a wrong match. Neither this rehearsal nor a generated fixture counts toward training or promotion.

## January 1 at 03:43 UTC

F1, F2 and H1 were at steps 11,684, 11,677 and 11,665. H2 was at 11,583. The [generated CPU timing](../../../experiments/icml2027/short_time_262/TABLES.md) separates prompt processing from the next 64 decisions. [Tracking the earlier passage](../../../experiments/icml2027/copy_path/DESIGN.md) tests whether carrying confidence between predictions requires keeping each source position. Neither study changes the four original models.

## January 1 at 04:04 UTC

At 524K, F1 was at 11,693 updates, F2 at 11,686 and H1 at 11,674. H2 reached 11,600 of 11,650 at 262K. The [compact continuation study](../../../experiments/icml2027/suffix_packed/README.md) is an isolated implementation comparison. It changes neither the original four readers nor the language-scoring paths.

## January 1, 04:43 UTC · Checking the opening directly

The [two-source table](../../../experiments/icml2027/source_262/TABLES.md) completes the registered step 11,650 comparison. F2 had a larger loss with extra context on both training sources. The [remote association protocol](../../../experiments/icml2027/remote_association/DESIGN.md) uses the final constructed development panel only after the native endpoint replay. Neither analysis changes the training decisions.

## January 1, 05:20 UTC · All four 262K endpoints

The [four-reader comparison](../DAY-2027-01-01.md#0520-utc--all-four-262k-results) includes the common-cost estimate, same-text Qwen comparison, revision counts and distance controls. All checkpoint bytes and both decision records per arm passed. The 4K reader with a full continuation index beat native 262K prediction on all 20 pairs, but beat the local index on only three. The [524K primary comparison](../../../experiments/icml2027/remote_endpoint/DESIGN.md) remains unchanged.

## January 1, 05:37 UTC · Paper through step 11,650

The [draft](../../../paper/icml2027/main.pdf) now covers all four 262K endpoints. The [day log](../DAY-2027-01-01.md#0537-utc--working-paper-through-262k) records the build and synthetic worker checks. The 524K training stage remained open.

## January 1, 06:13 UTC · The limit of repeated linear reads

At 06:13 UTC all four original readers were running at 524,288 positions per sequence. F1 had reached 9.7483B training positions, F2 9.6896B, H1 9.5722B and H2 8.9430B. H2 completed two restart comparisons on eight ranks with a maximum sampled absolute difference of 1.46 × 10⁻¹⁰. Its separate execution replay passed with 1.24 × 10⁻¹⁰. The saved step 11,652 establishes continuation. The full profile through step 11,770 and the primary endpoint at 11,778 are pending. The four requests used 32 H100s and QR7 used its separate 32. The standalone evaluation stayed stopped. The sealed split remains unopened.

The [bound](../../../experiments/icml2027/read_envelope/README.md) applies only to normalized linear weights. The [device diagnostic](../../../experiments/icml2027/generated_device/NODE.md) is awaiting the four terminal receipts.

## January 1, 06:35 UTC · Matched exposure and context

At 06:35 UTC F1, F2, H1 and H2 had respectively processed 9.8238B, 9.7651B, 9.6477B and 9.0101B training positions. All four remained in the 524,288-position profile on eight H100s each. QR7 used its own temporary allocation of 32. No additional request was made. Step 11,652 was the latest verified save in each run. The first 524K profile closes at 11,770, eight updates before the 10B endpoint. The standalone test remains stopped and the held-out split stays sealed.

[Stage comparison](../../../experiments/icml2027/stage_results/README.md) · [Revision and language effects](../../../experiments/icml2027/read_factorial/TABLES.md) · [Unused training suffixes](../../../experiments/icml2027/paired_tails/README.md) · [Daily summary](../DAY-2027-01-01.md#0635-utc--how-much-long-training-text-can-the-reader-actually-use)

## Three 10B endpoints · January 1, 08:46 UTC

F1, F2 and H1 finished all 10,000,000,000 positions and passed the [524K development check](../../../experiments/icml2027/gate_margins/DECISIONS.md). H2 was in its 120-update profile at 9.4464B positions. Eight H100s served this last reader and QR7 retained a separate 32. The [settled optimizer time](../../../experiments/icml2027/stage_account/TABLES.md) reached 727.8460 H100-hours. [Campaign room](../../../experiments/icml2027/qr7_account/TABLES.md) was 4,756:46:32 in hours, minutes and seconds after all open reservations. This includes a full hold for QR7.

F2 gained 0.408% over F1 at equal exposure. Its additional gain with 16K instead of 4K input remains uncertain. On [distant arithmetic](../../../experiments/icml2027/sums_262/README.md), F1 generated all four answers in two families and F2 in none. Both located every requested pair of pages. The [next intervention](../../../experiments/icml2027/endpoint_correction/README.md) separates two uses of the query at fixed model weights. Keep the development and independent evidence separate.

## Four completed readers · January 1, 12:00 UTC

F2 has the best ordinary 16K loss of four completed 10B runs. It saves **0.419%** [0.229%, 0.603%] over F1 at the same estimated optimizer cost. The [common cost analysis](../../../experiments/icml2027/terminal_cost/README.md) falls short of the 0.5% target. All four retrieve every distant original fact, but the [new value](../../../experiments/icml2027/literal_control/TABLES.md) arrives just 108 tokens before the query. No reliable ordinary benefit specific to using more context emerged.

The [matched 524K replay](../../../experiments/icml2027/remote_endpoint/README.md) did not pass the joint language criterion. A [short neural window with a long continuation index](../../../experiments/icml2027/short_endpoint/TABLES.md) beat the native long reader in 20 of 20 pairs. Evidence for useful information in the oldest positions remains inconclusive. Qwen3.5-4B still leads on all 16 shared texts.

The [four training records](../../../experiments/icml2027/stage_account/TABLES.md) closed with 770.9687 qualifying H100-hours. The next step is an arithmetic and restart diagnostic using generated D2 inputs. The [full report](../DAY-2027-01-01.md#1200-utc--four-readers-finish-10b-positions) records why confirmation stays sealed.

## F2 with its trained weights frozen

Using the [second correction](../../../experiments/icml2027/endpoint_correction/TABLES.md) improved 116 documents and worsened 140 at 16K. The saving of −0.000105 nats per target has a paired interval spanning zero. Keep the effect of a second read at inference distinct from differences induced during training. The [working draft](../../../paper/icml2027/main.pdf) covers the four trained endpoints. The [generated D2 numerical check](../../../experiments/icml2027/diagnostic_summary/TABLES.md) concerns a separate proposed training implementation and does not change those checkpoints.

## January 1, 13:12 UTC — Beyond lookup

A [small classifier](../../../experiments/icml2027/pair_probability/TABLES.md) read both selected pages and learned the generated relation at matching offsets. It fell from 192/192 to 96/192 when the offsets differed. This [development check](../DAY-2027-01-01.md#1312-utc--combining-retrieved-values-and-rechecking-d2) bypasses the trained network. Separately, [D2](../../../experiments/icml2027/stable_device/DESIGN.md) must pass its numerical comparison before any timing.

## January 1, 14:41 UTC — A fixed-condition alternative

The 10B checkpoints are unchanged. The separate [strict D2 measurement](../../../experiments/icml2027/stable_device/TABLES.md) reproduced all arithmetic controls but reached 78,518 positions/s at 131K. These generated tokens provide no evidence about the trained F2 reader. A [frozen P2 writer](../../../experiments/icml2027/neural_pairs/TABLES.md) exposed both values to a classifier at matching offsets. [All 12 trained tiny students](../../../experiments/icml2027/edit_contrast/TABLES.md) remained at half accuracy on the four-record task.

## January 1, 15:22 UTC — Equal reads at the last checkpoint

Using the final F2 weights with one read scored 3.675709 against F1 at 3.690513 on the [paired 16K CPU replay](../../../experiments/icml2027/first_read/TABLES.md). The advantage was also present at 4K. There is no measured latency gain yet. The separate [generated decoder trial](../../../experiments/icml2027/unit_summary/TABLES.md) concerns D2 training and supplies no language score for F2.

## January 1, 16:22 UTC — Timings and the opening’s values

The [one-read measurement](../../../experiments/icml2027/first_latency/TABLES.md) used the final F2 parameters. A shorter proposal did not consistently shorten a complete CPU request. [Holding addresses fixed](../../../experiments/icml2027/remote_association/TABLES.md) failed to identify a loss benefit from associating remote keys with their values. The separate [eight-card D2 comparison](../../../experiments/icml2027/graph_device/TABLES.md) improved training throughput on generated inputs. No new language model was trained in that trial.

## January 1, 16:42 UTC — How much work can be removed?

Using [one read at prediction time](../../../experiments/icml2027/first_read/) retained the short-window F2 loss advantage. The [paper appendix](../../../paper/icml2027/main.pdf) records this result alongside inconclusive evidence for speed and use of the distant opening. The [next component experiment](../../../experiments/icml2027/reuse_device/DESIGN.md) asks whether avoiding repeated teacher and decoder conversions shortens a generated update. A separate integrated run would have to establish a rate.

## January 1, 17:08 UTC — Can an interrupted copy resume?

With the final F2 scores held fixed, [tracking alternative alignments](../../../experiments/icml2027/alignment_repair/TABLES.md) improved only two of 20 paired comparisons against the keyed baseline. It proposed the true continuation at 55 of 562 active sites. Keep the original predictor. Separately, the [generated D2 measurements](../../../experiments/icml2027/reuse_summary/TABLES.md) favored teacher capture and decoder projection refresh. Neither component study changes the final F2 weights or the training cost already incurred.

## January 2 · Separate retrieval training and ordinary text

[Four QR7 worker histories](../DAY-2027-01-02.md) · [Calibrated reader](../../../experiments/icml2027/calibration_report/README.md) · [Generated D2 timing](../../../experiments/icml2027/combined_device/TABLES.md)

QR7 continues on copies of earlier weights and the four original runs remain closed. F1 reduced false copies late in QR7. On the original 10B checkpoints F2 retains the best average language loss. They measure different outcomes.

With 3,840 prompt tokens for F2 and 16,128 for an external sparse index, calibrated prediction scored 3.26635 nats per target on 240 development histories. Cropping only the index cost 0.05784 nats. On constructed 524K histories it beat a recent-only control in 8 of 20 pairs and all three intervals included zero.

The next [same-prefix comparison](../../../experiments/icml2027/context_trial/DESIGN.md) is on the shifted development panel. The 62-candidate contextual method still scans prior positions. Its deployment cost and the separate contribution of the second read remain open.
