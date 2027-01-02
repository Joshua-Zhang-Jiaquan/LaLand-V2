# Can a 4K neural input support a 16K contextual reader?

## Why test this next?

On the [aligned histories](../history_profile/README.md), extending the lookup alone helped calibrated copy. The full contextual reader still scored 0.394745 nats better than that short path on F2. Its gain from longer history could have come from lexical counts, semantic addresses, an interaction between them, or the accompanying change in decoder states. This experiment varies what the external reader sees while keeping a short decoder and its trained pointer fixed.

Freeze this comparison after both aligned widths and the fixed 75/25 blend are known and before measuring any new crossed forecast. The intervention of interest uses the original contextual reader. Do not fit any weights here. Do not replace the registered choices or use this panel to select a new threshold. No results at longer lengths, generalization to unseen documents or GPU serving claims follow.

## Inputs and interventions

Use the original F2 step 11,778 at 10B positions, seed 42, with both internal queries enabled. Keep the same 64 familiar texts in the [original shifted order](../context_trial/DESIGN.md) and their last 256 accepted labels. The first prediction has 3,840 or 16,128 visible IDs. Give the neural model exactly the last 4,096 IDs including the suffix when measuring any new path. Reset its positions, state and pointer at the crop. Score under the true prefix. Keep the long lexical store available before the first forecast. Refresh all lexical and semantic support only after each accepted ID.

| Path | Neural input | Lexical history | Semantic keys | Forecast |
|---|---|---|---|---|
| N4, N16 | 4K or 16K | None external | None external | Native with trained pointer |
| C4, C16 | 4K or 16K | Aligned | None | Calibrated copy |
| C4_16 | 4K | 16K | None | Calibrated copy with complete greedy information |
| L4, L16, LX | 4K, 16K, 4K | 4K, 16K, 16K | None | Full lexical |
| S4, S16, SX | 4K, 16K, 4K | 4K, 16K, 16K | None | Shared gate |
| R4, A4, R16, A16 | Aligned | Aligned | Aligned | Contextual or separate confidence |
| RL, AL | 4K | 16K | Last 4K only | Contextual or separate confidence |
| RA, AA | 4K | 16K | Earlier archived states and last 4K | Same two readers |
| RP, AP | 4K | 16K | Misaligned earlier states and last 4K | Same two readers |

The 4K trace alone lacks the probabilities of some words seen only before the crop. Recapture the neural forecast. Use the **short** pointer-adjusted distribution for every ID in the long visible dictionary and its complementary unseen set. Use the raw short vocabulary scores where the original unseen grouping requires them. The long vocabulary, successor offers, novelty classes, context diversity and exposure features must follow the original prefix cutoffs. No accepted ID can affect its own prediction.

The local semantic path uses only the last 4K keys for similarities, confidence-weighted searches, conditional histories and semantic opportunities. Form local masses over the observed words there, then lift to long word IDs before selecting the 62 explicit candidates. Keep the two residual groups. Old-only candidates have zero semantic mass. Never introduce dummy old keys. In the archived path use the causal FP32 expansion of the original F2 BF16 keys from positions 0 through 12,287, followed by the independently captured 4K keys. Earlier keys precede every scored target. For the placebo rotate just these first 12,288 states by 6,144 positions, leave the associated word slots and lexical history unchanged and recompute address features. This preserves the set of states and their phases modulo 32. It breaks bindings and some adjacent transitions. It cannot isolate a single learned feature.

## Admission checks

- Authenticate the parent release, base checkpoint, reader choices, original scores, ordered source hashes and targets. Reproduce all aligned paths from the earlier records. Use the 4K native records as the identity reference. Require identical 4K hidden bits, targets, top scores, top IDs, entropy, dictionary overlap and short-prompt projection counts. Check full-history support, first occurrence boundaries, normalization and unseen group assignments. Reproduce the earlier C4_16 likelihood for each target and all earlier aligned levels. The missing greedy decisions are new measurements.
- Run the original suffix mutation and lexical support checks throughout. On the first document test changed suffixes starting at 0, 15, 16, 31, 32, 123 and 255. Require unchanged forecast information through the changed position. Use a common observed prefix when examining the dictionary. Compare accepted losses and hits only **before** the changed position. Also change only the first 12,288 IDs and require exact short neural parity. Check the semantic adapter with local width equal to full width against the unmodified contextual path. Verify hole positions, eligibility and mass conservation independently.
- Score with the existing frozen models. Keep the 62-candidate cap and the same previous and current confidence features on all contextual paths. Preserve identical IDs and predictions on repeated runs. Allow absolute numerical discrepancies up to 2 × 10⁻⁵ nats in an independent prefix check when a changed future vocabulary layout can reorder floating-point summation. Require bitwise agreement on native identity and unchanged aligned reruns. Report any ambiguity and stop an affected comparison if a check fails.

## Twelve paired comparisons

Subtract the right loss from the left. Positive gains favor the right reader. Use the [width procedure](../width_trial/DESIGN.md) for one family of 12 simultaneous 95% intervals and show pointwise intervals as well. Resample 16 whole documents within each of four domains, sharing each draw across all paths, for 20,000 draws at seed 177313. Include every accepted target. Also report the domain means, greedy hits gained and lost, document outcomes and the four previous-occurrence contributions from [the earlier breakdown](../history_profile/DESIGN.md). The groups are descriptive.

| No. | Left − right | Question |
|---:|---|---|
| 1 | L4 − LX | Value of older lexical evidence alone |
| 2 | S4 − SX | Same change after the shared gate |
| 3 | R4 − RL | Value of older lexical history at short semantic width |
| 4 | A4 − AL | Same change with the fitted alternative |
| 5 | RL − RA | Value of adding archived semantic keys |
| 6 | AL − AA | Same archive with the alternative |
| 7 | RP − RA | Value of old state alignment |
| 8 | AP − AA | Same alignment with the alternative |
| 9 | RL − R16 | Quality gap using only short semantic keys |
| 10 | RA − R16 | Quality gap with the archive |
| 11 | C4_16 − RL | Gap versus calibrated copy at the same neural and lexical width |
| 12 | SX − RL | Gap versus the shared lexical reader at those widths |

Require a positive lower bound and a mean of at least 0.01 nats for each of three separate benefit checks on 3, 5 and 12. Require the upper bound on 9 below 0.05 to say the local version retains quality to that tolerance. Require positive lower bounds on both 5 and 7 to support a contribution from aligned archived states. A constant contrast cannot satisfy any check. Report all outcomes together.

## Cost

Per request the 12,288 older uint32 IDs occupy 48 KiB. The archived path additionally requires 15 MiB of BF16 states at width 640 and their prior computation. The local path needs no older neural states. Include a ledger for arrays, addressed positions, lexical work, capture time and offline CPU scorers. Separate the cost of prior neural computation from incremental request work. Keeping a 16K word store still incurs construction, lookup, candidate and vocabulary work. A shorter semantic matrix alone cannot establish constant memory, retrieval at 262K or a serving speedup. The [bounded address study](../sketch_trial/DESIGN.md) tests an explicitly capped search separately.
