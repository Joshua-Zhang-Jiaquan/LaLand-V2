# LaLand-V2 · Make distant evidence useful at 524,288 tokens

**December 28 update.** The [200M block pilot](../../experiments/hl-block200/README.md) supersedes the proposed next Muir training run. It has a separate two-arm screen and staged 10B position budget. The standalone 524K diagnostic remains held. The previous evidence and formal release criteria below remain on record.

December 28, 2026 · [4K training](ROUND2.md) · [16K design](PLAN.md) · [Evaluation protocol](../../HL.md#evaluation-and-context-promotion)

**Target.** Answer questions using evidence more than 262,144 tokens back in a 524,288-token stream. Report the exact prompt length, evidence distance, uninterrupted state length, page retrieval, answer quality and cost separately. Passing a memory allocation or streaming test alone cannot establish useful context.

## Evidence and decisions

- At step 1,250 C (direct with archive) improved 4K CE over A (L-only) by 0.002471, or 0.061%, for 24.5% more H100-hours. A remains the reference. B without archive finished at 4.066725, just 0.000049 below C. The 4K archive comparison is inconclusive. Finish D and compare D with C to isolate refinement. Use matched steps and report the closest measured cost points. Never treat a profile as counted training.
- On [256 development documents](paired-dev256.json) the earlier iterative pilot and L-only both gained slightly going from 4K to 16K. The head-to-head interval spans zero. H/L retrieved the right page on 1 of 40 trials at 16K and neither model recovered a complete answer. This motivates separate tests of retention, selection and use of correctly selected evidence.
- Keep the original trainer, model weights, tokenizer and 4K runs immutable. Use one eight-H100 node per V2 allocation, priority 4 in the existing project. Count other live GPU commitments toward the 16-H100 ceiling. Keep confirmation and test sealed. Do not start production, a model enlargement or a 10B run under this protocol.

## First modification and test

Use a frozen development-only harness before changing any weights. Each page pools 16 anchors at stride 8, or 128 tokens. The native 1,024 pages cover at most 131,072 positions. The repository evaluator already supports expanding the runtime archive. Compare native capacity with 4,096 pages and record whether the correct page is still eligible. Measure L-only on the same prompts.

1. Stream to 524,288 with state carried across segments. Use English and Chinese documents from the frozen panel as distractors. Label concatenated prompts as constructed tests. Place evidence before, near and after the halfway point. Include absent-evidence controls. Count exact four-token answers, correct page in top four, correct first token and target loss. Separate distances strictly above 262,144. Check finite caches, actual history size, peak GPU memory and throughput.
2. On the same final query, force the correct eligible page into the selected set. Compare with ordinary selection and a wrong-page control. Keep the query, position, model and preceding state identical. Report this privileged diagnostic separately. A forced answer never counts toward promotion.
3. If correct selection improves answer loss over both controls, test a separate page-ranking objective at annotated query anchors, with earlier pages only. If forced access fails, first test a content-preserving key/value readout and measure the feedback signal at answer positions. If the readout responds but the gate suppresses it, isolate a gate change in a separate experiment. Change one variable per run. Include negative results. Do not assume the direct planner is the winner.
4. Run the same development tests on matched new checkpoints. Before making a capability claim, replace shared-prefix diagnostics with independent trials and natural long documents. Use two languages, ten depth bins, at least 20 trials per language, paired evidence removal, latest-value edits and unrelated-key controls, plus 10,000 paired document bootstrap draws. Report the number of independent documents. Keep the final held-out comparison separate.

## Training ladder

Finish 4K training first. The first extension reuses each verified step-1,250 parent, the original L foundation, seed 42, BF16, eight DDP ranks and the pinned 3,815-step horizon. Use the normal replay path. An extension inherits the parent optimizer and rank RNGs. Use disjoint data at each stage and exclude all pilot splits, benchmark records, earlier training and the 256 development shards. Save checkpoints and run the fixed development evaluation at each 32-update boundary and the endpoint. Keep validation costs and repeated work separate.

| Context | Global windows | Updates per arm | Positions per arm | End step on full path | Archive pages |
|---|---:|---:|---:|---:|---:|
| 16,384 | 32 | 128 | 67,108,864 | 1,378 | 1,024 |
| 65,536 | 16 | 128 | 134,217,728 | 1,506 | 1,024 |
| 131,072 | 16 | 128 | 268,435,456 | 1,634 | 1,024 |
| 262,144 | 16 | 128 | 536,870,912 | 1,762 | 2,048 |
| 524,288 | 16 | 128 | 1,073,741,824 | 1,890 | 4,096 |

These are planning budgets. Only 16K is the next training stage. At 16K use 4,096 windows with 1,024 linked records and 3,072 plain windows. Schedule 410 span, 256 related, 205 math and 153 update tasks. Verify causal evidence, answer masks, source balance, duplicate groups, disjointness, exposure and exact window order. Use fresh 16K stores, with independent sealed partitions. Profile each arm separately for 120 updates after a save/restore probe. Require finite gradients, no skipped targets, verified checkpoint payloads, at most 70 GiB reserved and 73 GiB estimated board memory. Re-estimate runtime and storage from measurements before advancing.

## Stop and promotion rules

- Primary comparison at 16K is C versus A. Require a positive lower paired 95% bound for A minus C CE, a gain at equal training cost, positive net exact recovery in each language and no more than 2% regression on 4K English or Chinese. B and D are diagnostic. If these checks fail, hold scaling and run the mechanism test above. Do not select a replacement winner from multiple exploratory contrasts without fresh validation.
- For every proposed cap above 64K, run the frozen trainer's formal 128K gate against the original 4K reference on the parent. Require at least 14/20 page hits, at least two net exact recoveries and language CE within 2% in **each** language. Preserve the 64K fallback store and its full position budget. Each linked task must reach 90% coverage in every applicable store. Recompute the horizon before each transition.
- At 524,288 repeat the language thresholds, and require the same rates on independent queries strictly beyond 262,144 tokens with at least 20 such trials per language. Measure throughput, peak memory and serving cost at equal lengths. The repository's separate 512K-to-1M promotion requires a 1M capacity check. A 1M extension is outside this plan.
- Lock one candidate on development before confirmation across seeds 42, 43 and 44. Require the locked quality and compute criteria before 10B. Any Qwen comparison must follow the separate accuracy, latency and serving-cost protocol.

## Implementation and evidence on December 28

[Evaluation code and reproduction](../../experiments/hl-nex-pilot/long_context/README.md) · [CPU stream checks](stream-smoke.json)

Both cache settings completed 524,288 positions on a tiny untrained CPU model. The native cache retained 0 of 5 far targets. The expanded cache retained 5 of 5. These counts describe eligibility for a read. Trained-model page selection and answer quality are pending.

Seven CPU tests passed. Preflight of the real bilingual development panel verified four paired constructed streams, 40 queries and 20 far queries spanning 288,485 to 498,149 tokens. A duplicate at a splice was caught and the generator now rejects colliding candidates before accepting an insertion. A local submission guard waits for all four matched checkpoints and available quota before requesting one eight-H100 allocation. This is not a scheduler receipt.

## 16K training readiness and a supervision risk

[Parent and store audit](audit16-AC.json) · [Source and target counts](exposure16.json) · [Weighting simulation](weighting16.json) · [Reproduction and launch instructions](../../experiments/hl-nex-pilot/long_context/README.md#preparing-the-16k-extension)

The unchanged packer built a disjoint 67,108,864-position training store. All 4,096 windows are full. The 1,024 linked windows contain 16,384 controlled queries. Every scheduled task is covered. The shortest gap from the latest evidence page start to query start is 4,570 positions. The remaining 3,072 windows contain one document each. All 11 sources have active targets. The A, [B](audit16-B.json) and C step-1,250 checkpoints passed payload checks and the trainer's extension validator through the **planned** step 1,378. No 16K updates have run. Repeat for D and review the matched 4K and frozen distance results before GPU qualification.

**Only 64,240 of 50,392,816 scored targets are linked answers (0.1275%).** The other linked tokens are masked. The mean contribution by token count across 128 global updates is 0.1318%, ranging from 0.0246% to 0.2962%. Every update includes both classes. These are objective coefficients before gradients, not measurements of learned influence. The short QA sources occur only in linked records, so matching source positions does not equalize source loss weights.

Keep the ordinary token mean for the primary comparison. If recall stays weak, add a separate matched development experiment before ruling out learning from distant evidence. Give linked answers 1% of the objective and plain labels 99%, averaged separately over each global update. The 1% is an exploratory choice. Use identical data, initial weights, RNG, schedule and positions for both A and C. Compare the change in C minus the change in A against the unweighted pair. Keep the original primary endpoint. Monitor task-level gradients, clipping, held-out 4K language CE and deep retrieval. Stop on nonfinite values or more than 2% language regression. Never combine this ablation with a change in the readout or gate.

The [offline simulation](../../experiments/hl-nex-pilot/long_context/src/weighting.py) replayed all 128 updates. A fixed 1% share would weight each linked label 3.40 to 41.03 times as heavily as a plain label within the same update. The simulated eight-worker gradient agreed with the global loss on a synthetic uneven batch. Implementation in the segmented backward path, GPU gradient checks and fresh qualification would be required before using this objective. It is disabled in the launcher.

Nineteen CPU tests passed across stream checks, curriculum, launcher argument simulation and weighting. GPU memory, throughput and retrieval at these new lengths remain unmeasured.
