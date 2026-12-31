# LaLand-V2 cycle four • development evidence

[Research draft, Tables 31 and 32](../../../paper/icml2027/main.pdf#page=24) · [Reproduce both tables](../../../paper/icml2027/reach_records.py) · [Completed 65K training stage](../stage_65/README.md) · [Matched 16K, 65K and 4K reference results](../stage_65/TABLES.md)

31 December 2026, seed 42. Four 200.7M-parameter readers are on a staged 10B-position curriculum. The scientific goal is to improve causal prediction as **usable** context grows, while measuring the cost of that improvement. We have evidence for lexical copying up to 16K. The case for a second learned query, for reliable improvement beyond 16K, and for closing the reference-model gap remains open.

[65K history and fixed-rule comparison](../cache_history_figure/README.md) · [Training and restart records](../restart_audit/RECOVERY.md) · [Matched results and source fingerprints](EVIDENCE.md) · [Training-side release history](../../../results/icml2027/cycle-four/README.md)

[Checkpoint inventory](../restart_audit/CONTINUATION.md) · [Targets without exact matches](../match_scope/README.md) · [One read over 16K with a 65K index](../read_tradeoff/README.md)

[Training cost at equal time](../cost_language/README.md) · [Ordinary text during 131K training](../wide_language/TABLES.md) · [Testing the effect of text beyond 262K](../remote_endpoint/DESIGN.md)

[Fixed-weight H2 and F2 controls](MECHANISM.md) · [State feedback controls](../state_intervention/README.md) · [Reducing repeated training work](../stream_state/README.md)

## Training decisions

The [stage decisions](../gate_margins/DECISIONS.md) separate retrieval from ordinary text. A 131K probe can pass when the useful evidence lies much nearer than 65K. The [continuous-history comparison](../source_131/README.md) replaces only text more than 65,536 tokens from the scored targets. Its primary endpoint is the end of 131K training. It uses future training records and has little English and no Chinese or QA coverage.

The [accounting table](../stage_account/TABLES.md) separates closed training credit from charges and reservations, including a [shared capacity overrun](../commitment_review/README.md) outside the four-reader controller. Use the [width scenarios](../width_forecast/README.md) to check sensitivity to slower updates and overhead. The candidate model and its matched control must pass independently. The frozen workers retain their original recomputation policy. The [verified matrix counts](../width_trace/TABLES.md) and [sampled activity](../width_activity/TABLES.md) quantify the extra work per position and its observed cost at 131K.

## Which result should guide the next experiment?

| Question | Result | Implication |
|---|---|---|
| Which reader predicts best so far? | At the [end of 65K training](../stage_65/TABLES.md), F2 leads F1 by 0.01803 nats on ordinary 16K text [0.01118, 0.02498]. The [flat comparison at 11,008](../wide_language/TABLES.md) gives 0.02021 [0.01328, 0.02710]. | Keep F1 as the matched control. The extra gain from extending the input from 4K to 16K remains uncertain. |
| Who tracks revised facts? | H2 led at [8,954](../order_65/README.md). At [10,882](../stage_65/TABLES.md), H1 recalled the latest value in 35 of 40 cases, H2 in 33, F2 in 25 and F1 in 23. H1 exceeded F2 by 25 percentage points [7.5, 42.5]. | Keep H1 as a revision control. A second read is unnecessary for the strongest observed revision score at this endpoint. |
| What does the second read add at inference? | On [110 training-stream histories](../read_paths/RESULTS.md) at update 8,954, adding the entire second correction to frozen F2 reduced NLL by 0.000134 at 65K [−0.000094, +0.000359]. | A within-model gain is unresolved. The [direct state-transition study](../state_loop/README.md) addresses a different question. |
| What has the largest observed language effect? | [Sparse continuation lookup](../suffix_transfer/README.md) improved F2 by 0.40283 nats on 236 ordinary development documents. F1 improved by 0.40378. [Repeated spans](../suffix_repeats/README.md) account for much of the effect. | Use an exact cache with a fixed copy weight as a strong baseline for both. No evidence here favors a more complex sequential weight update over that control. |
| Does carrying source identity help? | [Source tracking](../offset_filter/README.md) changed 397 of 60,416 F2 predictions after pooling and increased NLL by 0.000493 [0.000181, 0.000822] against equal weighting with the same copy mass. | Keep the fixed lexical baseline. The predeclared test failed. |
| Does a longer cache help? | At fixed neural input, going from a 4K to 16K cache improved F2 by 0.07473 nats [0.04984, 0.10334]. On [a separate 40-row packed panel](../suffix_cache/README.md), going from 16K to 65K gained 0.00287 [−0.00289, +0.01157]. | Preserve both shorter controls. Avoid comparing effect sizes as a learning curve because the panels and checkpoints differ. |
| What happened on continuous records? | The same cache expansion improved F2 by 0.06138 nats [0.01344, 0.12342] on [110 scheduled training records](../suffix_history/README.md). Substituting unrelated older content cost 0.06305. | This concerns in-stream lexical reuse. Repeat with independently allocated development records before making any generalization claim. |
| Is extra context useful beyond 65K? | The [131K baseline](../source_131/README.md) at step 10,882 found a controlled linear contribution of +0.00383 nats, but the native 65K minus 131K difference was −0.00235 [−0.00742, +0.00308]. | Repeat after 131K training. These 36 future training pairs are mostly math. |
| Can a single decoder use both address ranges? | [Two pointers with the same decoder](../scope_mix/README.md) reduced baseline NLL by 0.00311 nats [0.00086, 0.00613] against the 131K global pointer. Its advantage over the restricted pointer or a 65K crop remains uncertain. | Keep the [post-training comparison](../scope_mix/DESIGN.md) fixed at step 11,394. |
| Can the model use older linear writes? | The [buffered intervention](../source_far/README.md) found that changing older content hurt loss with the copy head off. [Downweighting older writes](../capped_memory/README.md) missed its main test. | Sensitivity to a prefix does not establish that the extra text improves prediction. |
| How far is the reference? | At [step 10,882](../shared_stages/README.md), native F2 trailed Qwen3.5-4B by 0.77674 bits per byte on 16 matched 4K texts. The gap with the same online cache on both was 0.63558. | The change since 9,728 is uncertain. Require matched text, tokenization and both controls. |

![Trained reader difference and within-reader intervention](../second_figure/second-8954.svg)

## Does exact matching narrow the gap to Qwen?

Applying the same causal index to both models reduced the gap by **0.14694 bits per byte** [0.07818, 0.24005] at step 9,728. This is 18.6% of the original gap on the [16 reused 4K texts](../shared_overlay/README.md). Qwen3.5-4B still leads on all 16. Most of the improvement comes from the lookup itself. Online weighting slightly underperformed the fixed rule for F2.

The [frozen F2 comparison](../read_tradeoff/README.md) asks how much accuracy one could lose by limiting the neural prefix to 16K and using only one read alongside a 65K index. Its interval on continuous training histories permits small gains or losses. On [40 packed development continuations](../read_tradeoff/PACKED.md), the shorter reader lowered loss by 0.01867 nats [0.01017, 0.02818]. Most of this difference came from shortening the neural history. It needs evaluation on independent intact records and a hardware comparison including index costs.

## What the compute controls show

- At [equal interpolated optimizer cost](../cost_language/README.md), F2 improves on F1 by 0.01199 nats at step 10,240. The later observed endpoint still has an interval spanning zero. H2 trails H1 at both observed endpoints. Both readers in each pair were trained separately.
- The [fixed-weight comparison](../trade_figure/README.md) separates window length and the second query. With equal lexical history, most of the packed-panel change comes from shortening the neural prefix. The second-query effect remains small and uncertain at both lengths.
- The [trained decoder check](../decoder_checks/README.md) compares decisions at generated prefixes of 4,124 and 65,308 IDs. The decoder agreed with all 20 native greedy IDs and all 80 dense-reference decisions. Numerical tolerances differ from the earlier sparse scorer. This exercise does not measure generation quality.
- [End-to-end CPU timing](../reader_cost/README.md) on matched generated IDs reduced median prefill from 2.298 to 0.590 seconds when shortening the prefix and using a single query. The median paired CPU-time ratio over the entire request was only 1.081. Later decoding dominated the total. No H100 inference speedup has been measured.
- The [pinned interval inventory](../boundary_snapshot/TABLES.md) compares update-end samples with the periodic GPU monitor. The [matrix work model](../width_work/README.md) predicts about 2.39 times as much work per 131K update as at 65K under the observed replay pattern. Verify the actual trace before using that forecast. No optimization was applied to these live workers.

- [Request-local BF16 weights](../reader_cast/TABLES.md) reduced CPU time for 64 synthetic decisions on F2 by a factor of 2.35 versus uncached inference. A second process gave 2.31. First prediction time stayed similar. A [six-triplet control](../cast_control/README.md) gave a 1.312× median paired speed ratio versus native autocast caching. The request cache held 381 MiB of BF16 copies.

## Context exposure and cost

- [Exposure audit](../source_figure/README.md) • In the registered 524K stage, 68,056 of 805,306,368 ordinary targets have more than 262,144 preceding positions from the same source. No packed row uses a single 524K record. The [source inventory](../parent_lengths/README.md) shows why stream continuity and data supply both matter. The [upper bound after repacking](../history_ceiling/README.md) is 0.83208% of ordinary targets even if every size-admitted record in the 540 groups is usable. QA contributes none. These counts describe the schedule and possible alternatives. Completion is tracked separately.
- [Real training efficiency](../efficiency_v4/README.md) • At 65K the current workers spend far less of their sampled time active than at 16K. [Avoiding outer checkpoint replay](../outer_ddp/README.md) cut backward segment executions from 52 to 36 in a small two-rank CPU rehearsal. An [active clipping check](../outer_clip/README.md) matched explicit gradient sums and two resumed optimizer updates. Keep these changes out of the frozen workers until a separate hardware qualification.
- [C++ continuation index](../suffix_native/README.md) • Storage for the measured fixed arrays is 1.75 MiB at 65K and 14 MiB at 524K. The CPU workload measures generated ID lookup and append. It excludes model activations, decoder, device transfers and the rest of end-to-end generation.

The [combined mask and target-index changes](../joint_ddp/README.md) passed eight two-rank CPU comparisons. GPU performance remains unmeasured. Live readers use the original implementation. The [gate margin report](../gate_margins/README.md) separates the retrieval and ordinary language requirements.

## Evidence boundaries

Replay the two boundary checks at the registered 65K stop. Use the linked decision table for each completed reader. A reader may advance only with a successful allocation closure, intact state, independent gate replay and a fresh phase, funding and capacity check. All four creation receipts must remain accounted for. The first 131K allocation is a qualification. Preserve the cost controls, one seed, aggregate 32-card cap and the separate round-wide minimum of 500 credited update hours.

There are no sealed scores here. The [paired revision tests](../revision_transfer/README.md), [two-hop controls](../relay_transfer/README.md) and [literal rule](../relay_literal/README.md) help distinguish address coverage from correct reasoning. Any paper should keep lexical recall, reasoning, causal likelihood and wall-clock cost as separate claims. No acceptance, scaling or submission decision follows from this snapshot.

## Reproduction

Start from the repository's experiment paths. Use a CPU thread and the frozen scoring implementation with [historical_reader](../historical_reader/README.md) when the current host review module differs from the worker. Follow each linked protocol for authenticated private inputs. All published results are case-free aggregates, source digests and synthetic checks. Earlier snapshots remain available. Never use an analysis checkout as the worker source.
