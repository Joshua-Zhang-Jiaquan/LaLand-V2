# Read once, refine repeatedly

**ICML 2027 research protocol** · [Long-term goal and evidence gates](LONG_GOAL.md) · [Progress](results/icml2027/STATUS.md) · [Prior pilot](results/hl-block200/README.md) · [Team](AGENTS.md)

Can repeated hidden-state computation over one reusable exact retrieval improve language prediction and distant recall at a matched cost? The proposed model must keep an iterative state mechanism. H/L separation and token diffusion are independent hypotheses. A single-pass result can falsify the paper claim.

**Active method question.** Does repeatedly updating a predictive state under fixed linear-memory conditioning improve causal modeling and distant reasoning at low cost? The [single-seed training round](results/icml2027/cycle-four/README.md) tests an evidence correction under a new query. The [direct state comparison](experiments/icml2027/state_loop/README.md) isolates the learned transition and continuous latent denoising. Treat retrieval, alignment and copying as controls. The active training target is 10B positions per staged run with at least 500 credited H100-hours per round. The primary external comparator is Qwen3.5-4B.

## Design

Use the 199,635,840-parameter length-adjusted block pilot at commit `a8a8e41` as the reference. Preserve the existing pilot, expose its loss normalization and record a frozen checkpoint comparison before attributing gains. The gated sparse prototype at `7583615` supplies numerical reference ideas only.

1. Keep the positive feature map, FP32 state and calibrated exact/linear partition. Compare additive, diagonal forget, diagonal write and combined gates. Cross decay with length correction. For selected pages, compare no correction, direct subtraction, removal of surviving writes and evicted-only background. Test against explicit FP64 exclusion.
2. Read the latest 16-token page plus two retrieved pages once per 32-token block. Compare recent-only, exhaustive and indexed routing. Start from four 12-bit random projection tables with 16 candidates each, deduplicate, shortlist 16 and choose two. Keep training-only oracle labels out of live routing. Meter insertion, staging, copies, cache misses, host index and archive storage. Claim bounded lookup only after implementation checks. The full archive grows with length.
3. Compare local prefix-conditioned plans and a separately committed persistent carry. Test tied deterministic refinement and continuous latent denoising, initially two rounds. Clean teacher targets are restricted to the training objective. Test one, two and four trained rounds, eight-round extrapolation and an untied equal-depth control. Retrieve once and commit once.
4. Test all eight combinations of hierarchy, token diffusion and state refinement. Compare strict causal predictions on identical suffixes. Count unique parameters within 2% across controls and measure executed FLOPs independently.

## Data, objective and gates

Train on the [111 audited Nex releases](results/hl-block200/inventory.json). Use equal global order within each seed pair, 75% plain and 25% linked windows with evidence, two-hop, arithmetic and update examples. Divide the inverse-mask-weighted plain sum by all plain positions and the linked sum by all active answers in the global update. Independently vary answer and router influence to identify the effect of normalization. Start at 0.99 plain, 0.01 answer and 0.05 router, with 0.01 state auxiliary where applicable. Screen answer weights 0.05 and 0.10 too. Retain the original pilot as a historical control.

| Width | Updates | Global rows | Positions |
|---:|---:|---:|---:|
| 16,384 | 8,833 | 32 | 4,631,035,904 |
| 15,936 adjustment | 1 | 16 | 254,976 |
| 65,536 | 2,048 | 16 | 2,147,483,648 |
| 131,072 | 512 | 16 | 1,073,741,824 |
| 262,144 | 256 | 16 | 1,073,741,824 |
| 524,288 | 128 | 16 | 1,073,741,824 |

Use BF16 and AdamW with betas 0.9/0.95, decay 0.1, clip 1, 64-step warmup and cosine decay to 10%. Peak LR is 0.0003 at 200M and 0.0002 at 1B. The initial 1B template is width 1,536, 24 query heads, four KV heads, FFN 4,096, 512-wide embeddings and 20/16 layers. Recount after architecture changes. Protect stage ends, best, recent, matched-cost and scientific comparison checkpoints until readback.

## Experiment sequence

| Phase | Deliverable |
|---|---|
| A | Frozen development diagnosis on matched A/B step 128, later B and the 16K endpoint. Test learned, forced correct, wrong, recency, shuffled, memory-off and evidence-removed behavior. Repair answer use first if forced evidence fails. |
| B | Seed 42 screens of 512 updates or 268,435,456 positions. Maximum 38 arms across six objective, four gate, four routing, four correction, four state, eight architecture, four depth and four interaction configurations. Reuse identical controls. |
| C | At most four finalists through 2,048 updates. Rank by causal NLL at matched compute, net exact recovery then serving cost. Lock one looped candidate and strongest single-pass control before confirmation. |
| D | Three independent 200M pairs from scratch at seeds 42, 43 and 44. After confirmation, run a matched 1B pair at seed 45. Ten billion positions per run, 80B total. Check both equal positions and equal GPU-hours with comparable context exposure. |

Keep the earlier pilot's own development gates. For new stages require verified finite profiles and safe replay. Carry forward the paired development language and retrieval checks at each boundary. Require 14/20 correct regions, two net exact recoveries per language and at most 2% short CE regression before progressing. Require a 128K check before work above 64K. Keep the separate diagnostic launcher held. A failed gate stops promotion.

## Validation

Measure internal masked CE separately from prefix-only next-token loss, AR perplexity and bits per byte. Keep four equal-weight domains. Score the same suffix with short, full, shuffled and evidence-removed context. Separate natural English and Chinese documents from constructed streams. Lock 200 independent memory trials per language and length over ten depth bins and a dedicated >262,144-distance subset at 524,288. Report retention, candidate and selected-page recall, answer given correct evidence, net exact, update and unrelated-key preservation. Separate oracle interventions from deployed results.

Pin RULER, LongBench, LongBench v2, BABILong, NoLiMa, HellaSwag, ARC, PIQA, WinoGrande, MMLU, MMLU-Pro, C-Eval, CMMLU, GSM8K, MATH-500, CMATH, BoolQ, OpenBookQA and isolated HumanEval+ exports and scorers. Compare dense GQA, windowed, efficient linear, sparse and hybrid single-pass controls at matched parameters and compute. Use the [Qwen3.5-4B review](experiments/icml2027/qwen4b/README.md) for the current target. Keep the Base diagnostic separate. Do not compare masked CE to AR perplexity.

Require at least 0.5% relative causal NLL improvement and five points net exact gain at matched cost, positive lower paired 95% bounds over 10,000 hierarchical seed/document draws and at least two positive seeds. Apply Holm correction to secondary confirmation. Require 70% region recall, 20% net exact per language on controlled single-key cases and independent >262K recovery. Cap short-language regression at 2%. Measure batches 1/8, TTFT, p50/p95, generation GPU-seconds per token and correct answer, accelerator/host bytes, power and length scaling. Require serving time ≤1.30× the efficient control. Target prefill scaling exponent ≤1.2 over 16K–524K.

## Operations and calendar

Use up to four independent 8-H100 workers. Qualify each new execution path with checkpoint replay, 20 warmups and 100 synchronized updates where possible. Favor both utilization metrics above 90% within 6% of the fastest stable throughput. Recompute costs daily. The four-week research allocation has a 7,500 H100-hour planning ceiling including the pilot/diagnosis 500, screening 900, finalists 500, confirmation 2,400, transfer 1,600, evaluation 900 and contingency 700. Parallelism does not enlarge that budget.

Dec 29–31 diagnosis, infrastructure, controls and author eligibility. Jan 1–4 architecture screening. Jan 5–7 finalist and protocol lock. Jan 8–13 confirmation. Jan 14–18 transfer and benchmark panel. Jan 19–21 independent replay, final review and anonymous release audit. The [ICML 2027 call](https://icml.cc/Conferences/2027/CallForPapers) sets Jan 14 and Jan 22 AoE deadlines for abstract and full paper. Prepare an eight-page anonymous LaTeX manuscript with impact and AI disclosures, separate appendix and immutable supplement. Defer if required 200M confirmation, long-range evidence or 1B replication is missing. No automatic submission.
