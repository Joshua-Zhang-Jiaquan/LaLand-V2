# LaLand-V2 cycle four • development evidence

31 December 2026, seed 42. Four 200.7M-parameter readers are on a staged 10B-position curriculum. The scientific goal is to improve causal prediction as **usable** context grows, while measuring the cost of that improvement. We have evidence for lexical copying up to 16K. The case for a second learned query, for reliable improvement beyond 16K, and for closing the reference-model gap remains open.

[65K history and fixed-rule comparison](../cache_history_figure/README.md) · [Training and restart records](../restart_audit/RECOVERY.md) · [Matched results and source fingerprints](EVIDENCE.md) · [Training-side release history](../../../results/icml2027/cycle-four/README.md)

## Which result should guide the next experiment?

| Question | Result | Implication |
|---|---|---|
| Which reader predicts best so far? | In the [ordinary 16K comparison](../restart_audit/RECOVERY.md), F2 beat F1 by 0.01309 nats at update 10,240. Their paired 95% interval was [0.00584, 0.02036]. | Carry F2 alongside the trained F1 control. Separate the learning trajectory from a fixed-weight intervention. |
| What does the second read add at inference? | On [110 training-stream histories](../read_paths/RESULTS.md) at update 8,954, adding the entire second correction to frozen F2 reduced NLL by 0.000134 at 65K [−0.000094, +0.000359]. | A within-model gain is unresolved. The [direct state-transition study](../state_loop/README.md) addresses a different question. |
| What has the largest observed language effect? | [Sparse continuation lookup](../suffix_transfer/README.md) improved F2 by 0.40283 nats on 236 ordinary development documents. F1 improved by 0.40378. [Repeated spans](../suffix_repeats/README.md) account for much of the effect. | Use an exact cache with a fixed copy weight as a strong baseline for both. No evidence here favors a more complex sequential weight update over that control. |
| Does a longer cache help? | At fixed neural input, going from a 4K to 16K cache improved F2 by 0.07473 nats [0.04984, 0.10334]. On [a separate 40-row packed panel](../suffix_cache/README.md), going from 16K to 65K gained 0.00287 [−0.00289, +0.01157]. | Preserve both shorter controls. Avoid comparing effect sizes as a learning curve because the panels and checkpoints differ. |
| What happened on continuous records? | The same cache expansion improved F2 by 0.06138 nats [0.01344, 0.12342] on [110 scheduled training records](../suffix_history/README.md). Substituting unrelated older content cost 0.06305. | This concerns in-stream lexical reuse. Repeat with independently allocated development records before making any generalization claim. |
| Can the model use older linear writes? | The [buffered intervention](../source_far/README.md) found that changing older content hurt loss with the copy head off. [Downweighting older writes](../capped_memory/README.md) missed its main test. | Sensitivity to a prefix does not establish that the extra text improves prediction. |
| How far is the reference? | At [update 9,728](../shared_interruption/README.md), unmodified F2 trailed Qwen3.5-4B by 0.79135 bits per byte on 16 matched 4K texts. | Use identical tokenizer-verified texts and both directions of each control before making a reference-model claim. |

![Trained reader difference and within-reader intervention](../second_figure/second-8954.svg)

## Context exposure and cost

- [Exposure audit](../source_figure/README.md) • In the registered 524K stage, 68,056 of 805,306,368 ordinary targets have more than 262,144 preceding positions from the same source. No packed row uses a single 524K record. The [source inventory](../parent_lengths/README.md) shows why stream continuity and data supply both matter. These counts describe the schedule. Completion is tracked separately.
- [Real training efficiency](../efficiency_v4/README.md) • At 65K the current workers spend far less of their sampled time active than at 16K. [Avoiding outer checkpoint replay](../outer_ddp/README.md) cut backward segment executions from 52 to 36 in a small two-rank CPU rehearsal. An [active clipping check](../outer_clip/README.md) matched explicit gradient sums and two resumed optimizer updates. Keep these changes out of the frozen workers until a separate hardware qualification.
- [C++ continuation index](../suffix_native/README.md) • Storage for the measured fixed arrays is 1.75 MiB at 65K and 14 MiB at 524K. The CPU workload measures generated ID lookup and append. It excludes model activations, decoder, device transfers and the rest of end-to-end generation.

## Evidence boundaries

Run the 65K development gates and the 131K probe at the registered stop. A reader may advance only with a successful allocation closure, intact state, independent gate replay and a fresh phase, funding and capacity check. All four creation receipts must remain accounted for. The first 131K allocation is a qualification. Preserve the cost controls, one seed, aggregate 32-card cap and the separate round-wide minimum of 500 credited update hours.

There are no sealed scores here. The [paired revision tests](../revision_transfer/README.md), [two-hop controls](../relay_transfer/README.md) and [literal rule](../relay_literal/README.md) help distinguish address coverage from correct reasoning. Any paper should keep lexical recall, reasoning, causal likelihood and wall-clock cost as separate claims. No acceptance, scaling or submission decision follows from this snapshot.

## Reproduction

Start from the repository's experiment paths. Use a CPU thread and the frozen scoring implementation with [historical_reader](../historical_reader/README.md) when the current host review module differs from the worker. Follow each linked protocol for authenticated private inputs. All published results are case-free aggregates, source digests and synthetic checks. Earlier snapshots remain available. Never use an analysis checkout as the worker source.
