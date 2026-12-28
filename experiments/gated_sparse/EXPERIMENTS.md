# Experiment design and LaLand-V2 handoff

December 28, 2026 · [Operator](README.md) · [Ten proposed arms](arms.csv) · [V2 context plan](../../results/hl-nex-context/PLAN-512K.md)

## Decision to make

Does selective forgetting plus exact recovery improve token prediction and distant answer quality enough to justify its cost over three recent pages and a linear background? If fixed recency ties learned routing at equal cost, keep the simpler reader. A lower attention reconstruction error alone does not settle this question.

## Connection to LaLand-V2

Use the [public matched comparisons](../../results/hl-nex-context/ROUND2.md) and the [public long-context protocol](../../results/hl-nex-context/PLAN-512K.md) for context. Keep three questions separate. Can the archive retain the evidence, can the router select it, and can the decoder use it? Retain the L-only, direct planner with and without archive, and iterative controls. The letters in [this proposal](arms.csv) are independent of the V2 labels.

### Proposed H/L interface

Test a coarse search over completed 128-token regions, then shortlisting of earlier 16-token pages, as a retrieval reference. Exclude the reserved newest page from ranking. Expand the two selected IDs and the newest page into distinct token indices. Never select a token from the target block. Log retained, shortlisted and selected page IDs separately in private evaluation records.

First compare the original log scale with the count-adjusted value

$$
\log c'=\log c+\log\min(1,n_{exact}/\max(1,n_{background})).
$$

Use consistent definitions of eligible exact and background token counts and record both counts. Keep the active block exact. Check mass by context length and diffusion step. Lock the weighting choice on development before testing learned decay. Count adjustment and decay can both suppress old evidence. If results change, run the full two-by-two weighting × decay comparison.

Introduce the diagonal state in the H history write first. Give L the frozen corrected state and selected keys and values for each block. Use the existing query heads, rotary positions, four diffusion steps and segmentation boundaries. Share the plan across passes. Recompute only the current queries, active block and normalized reads. Log parameter deltas, optimizer cost and the number of archived tokens. Keep a full Muir branch as a separate control because its erase operation changes the transport equation. The reference here covers only a single head and the router objective. It has no dependency on the in-progress trainer.

Follow the [V2 development protocol](../../results/hl-nex-context/PLAN-512K.md) for matched plain and linked examples. Validate target alignment, evidence order, disjoint source groups and uniqueness. Compare the same evaluation suffix at short and long lengths. Report full answer accuracy and target loss with evidence present, removed, updated or replaced by unrelated evidence. Keep fixed-mask losses and complete sampled answers separate.

## Order of experiments

1. **Correctness.** Run [the CPU tests](test_reference.py). Before model integration, additionally compare segmented and unsegmented outputs and gradients, corrupt future blocks, permute selected pages, test an all-masked first pass and check checkpoint replay. Test FP32 accumulation with BF16 projections against direct FP64 sums. Report maximum error and any page-ranking flips. Exercise archive evictions, duplicate IDs, empty history, underflow and cancellation.
2. **Frozen diagnostics.** Compare dense, linear-only, sparse-only, recent-only with linear background, random eligible pages, learned pages and deliberately overlapping reads, holding weights and corruption fixed. For remote routing, compute independent optimum pairs per pass and a shared optimum by enumerating the same shortlist. Compare the unrestricted optimum on short prefixes. Treat forced pages and oracles as privileged diagnostics. Report token loss and reconstruction error separately.
3. **Matched training.** Use the ten arms below with paired training seeds. Fix the data order, tokenizer, source-token exposure, maximum context, optimizer schedule, common initialization where shapes allow and checkpoint cadence. Match parameters within 1% by adjusting feed-forward widths and report actual counts. Report both equal-token and matched training cost results. Charge all auxiliary forward passes and teacher reads. Match tuning budgets. Keep training examples separate from the held-out panel.
4. **Routing ablations.** Hold decay and candidate generation fixed. Compare the reconstruction teacher, first-pass-only routing, paired four-step routing and reselection after each pass. Include a same-budget three-recent-page control. Measure the union of pages loaded, mass on each partition, page hits at each stage, sampling variance and all four passes of latency. Compare a shared route against a refreshed route at equal wall time as well as equal page count.
5. **Capacity and transfer.** Test 4K, 16K, 64K and 256K only where training context and qualification permit. Follow the V2 ladder including intermediate caps for V2 promotion. Test 524,288 positions with evidence strictly farther than 262,144 tokens as a separate development diagnostic. Report natural documents separately from synthetic insertions or concatenated distractors. A capacity pass establishes retention only. Do not infer a 524K training result from a stream check.

## Proposed progression

Screen all ten arms on small models with three paired seeds. Continue the strongest candidates alongside a fixed recency control. Compare two finalists at a larger parameter count with independent initializations and two paired seeds. Decide on longer continuations only after measuring the cost and the development results. Restore optimizer state, count prior tokens once and fix the learning-rate horizon before early comparisons. This design is independent of the [existing V2 decision rules](../../results/hl-nex-context/PLAN-512K.md).

## Analysis and decision rules

- **Primary comparison** uses H versus F on paired held-out denoising loss. Also compare H versus G to isolate router supervision and G versus E for selective forgetting. Use document-level paired resampling within language and domain, report 10,000 bootstrap draws, per-seed results and between-seed spread. Predeclare secondary contrasts and correct for multiple comparisons before claiming a win.
- **Go forward** only if H beats F with a positive lower 95% bound for F minus H loss, shows a gain at matched cost and improves ordinary distant answer recovery without more than 2% English or Chinese regression at 4K. Otherwise retain fixed recency and localize failures before scaling. Confirm a locked candidate on fresh data. Apply the stricter existing V2 gates to any change proposed for V2.
- **Evaluation** includes bilingual distant retrieval, conflicting updates, associative recall, absent-evidence false positives, exact full answers, complete four-pass generation quality and next-byte scores on identical text. Compare AR and DLM using common tasks and generation cost. Never rank them by raw CE versus masked denoising loss.
- **Systems** measurements include matched device type and batch, prefill, first block latency, median and p95 generation latency, committed tokens per second, memory per stream, reserved and peak memory, archive metadata, total GPU-hours, fraction clipped and nonfinite events. Publish aggregate curves and loss definitions with the exact code revision and evaluation protocol.
