# Next round · Can H use distant evidence at a competitive cost?

[**Next stage · 524,288-token context**](PLAN-512K.md) · Development diagnostics, linked training and promotion rules.

[Current evidence](README.md) · [Pilot decision](../hl-nex-milestone/FINAL.md) · [Proposed configuration](round.json) · [Budget check](../../experiments/hl-nex-pilot/context/round.py)

**[First stage submitted on December 28](ROUND2.md).** Keep the existing BF16 L-only model as the reference. The next investment should be a small development experiment that explicitly rewards use of earlier evidence. Hold the production run, model enlargement and the 10B extension. The submitted job covers frozen evaluation and 4K training. The 16K extension is pending.

## 1. Establish a credible test first

- Build a separate development panel with at least 64 independent 16K documents per domain. The current English and Chinese pools have one eligible document each. Obtain additional rights-cleared development records before spending training compute. Exclude overlapping documents, duplicate groups, token hashes, benchmark overlaps and prior training data. Keep confirmation and test sealed.
- Freeze document IDs, query depths, masks and the scoring code before training. Reserve one document per independent retrieval trial. Include both English and Chinese, ten depth bins, evidence present and removed, latest-value edits and unrelated-key controls. Run the existing endpoints on the new panel before fitting any new model.
- Score the same final 256 targets under 512, 4K and 16K resets. Report CE, effective context gain (4K CE minus 16K CE), the H archive-off intervention, top-four page hits and four-token exact match above the removed-evidence baseline. Also score ordinary 4K text and the four-domain mean. Preserve separate accuracy and latency measurements for later deployment decisions.

## 2. Use a compatible common branch point

The step-3,815 endpoints have zero updates left on their pinned 3,815-step schedule. Step 3,750 leaves 65, below the 120-update profile minimum. The frozen trainer restricts deferred synchronization and associated retained activations to 4K L-only and iterative runs. The context importer also requires the same parent configuration except for capacity, windows and context. Directly reusing an optimized parent would violate these checks.

Use the original step-954 L foundation with its optimizer and rank RNGs. Verify all ten payloads and produce a traceable import for the common 8 × 2 layout using the [existing migration approach](../../experiments/hl-nex-pilot/endpoint/README.md). Validate hardware compatibility, payload identity and gradients before use. The native 16 × 1 layout cannot be passed directly to the 8 × 2 direct-planner fork. Preserve the original checkpoints and horizon. Use the same ordinary trainer path for all four arms and both stages, with deferred sync and the pilot-specific retention flags disabled. Use a 512-row CE chunk throughout.

| Arm | Training variant | Archive | Question |
|---|---|---|---|
| A | L-only | Off | How much does the recurrent token model remember by itself? |
| B | Direct planner, `slow` | Off | Does a second recurrent pathway help? |
| C | Direct planner, `slow` | On | Does page retrieval add value over B? |
| D | Iterative H/L, two rounds | On | Does iterative refinement justify its cost over C? |

Use seed 42, BF16 and a single eight-H100 allocation at a time. Count other scheduled work against the 16-H100 ceiling. Profile A and C first. Require a successful save and restore, finite updates, matched data and masks, measured throughput, peak reserved memory within 70 GiB and estimated board use within 73 GiB. Check gradients on a shared update after any layout migration. Stop to fix qualification failures before starting the four-arm comparison. Reserve enough storage for publication and all recovery copies before launch.

## 3. Spend a fixed development budget

| Stage per arm | Steps | Scheduled positions | Global windows | Microbatch × accumulation per GPU |
|---|---:|---:|---:|---:|
| 4K common schedule | 955–1,250 | 155,189,248 | 128 | 8 × 2 |
| 16K linked extension | 1,251–1,378 | 67,108,864 | 32 | 1 × 4 |

Both stages use 524,288 positions per update. The 296-step 4K stage covers H's 200-step warmup. The 128-step extension clears the 120-step profile minimum. Four arms together require **889,192,448 new training positions** before profiles, probes, validation and retries. The [configuration check](round.json) covers shapes, schedule and requested tasks. The data release, import and GPU checks remain pending. Estimate runtime from each new measured profile and include validation, storage and replay costs. Earlier optimized throughput is unsuitable for predicting this path.

For 16K, freeze 4,096 full windows per arm, with 1,024 linked windows (25%). The repository scheduler requests 410 span, 256 related, 205 math and 153 update windows. Use the same order across arms, enforce the 90% per-task coverage rule and audit the other 3,072 windows for source balance and exclusion conflicts. Retain the 4K ancestor ledger and original foundation. The store must pass [extension checks](../../HL.md#evaluation-and-context-promotion) before use.

## 4. Decide before expanding

1. Compare A, B, C and D at matched steps and at the L-only measured H100-hour ceiling. Record elapsed time including saves and validation, plus separate qualification and retry costs. Score every 32 extension updates and retain both sides of the cost boundary.
2. Use paired 10,000-draw document bootstrap intervals stratified by domain. Predeclare C versus A as primary. B versus C isolates archive value and D versus C tests iterative refinement. Treat secondary contrasts as exploratory. A candidate must improve 16K CE over A with a positive lower bound for A minus candidate, win within A's compute budget, and improve evidence-dependent exact match in both languages. Require 4K English and Chinese CE to stay within 2% of their matched references. Report misses, failures and seed uncertainty.
3. If no candidate qualifies, keep A. Diagnose whether the failure is page selection, feedback or decoding before changing the gate or introducing an auxiliary retrieval objective. Make one change per subsequent experiment. If one qualifies, lock that candidate before any confirmation. Require confirmation across seeds 42, 43 and 44 and a compute gain before promoting to 10B. Keep the final test untouched.
4. Only advance through 64K after a separate data and memory review. The existing 128K promotion check uses 20 trials per language, at least 14 page hits and a net gain of at least two exact matches over removed evidence in each language, with English and Chinese CE within 2% of frozen 4K references. Later 512K checks also require capacity evidence. The [locked Qwen comparison](../../HL.md#locked-comparison) separately requires task accuracy, batch 1 and 8 latency and GPU-seconds per correct answer.

These decision thresholds for the proposed 16K screen are recommendations. The existing release rules for later stages remain unchanged.
