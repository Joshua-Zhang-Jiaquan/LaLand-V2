# Choose both neural pages and ID mixing with the same gate

[Study design](../../../experiments/icml2027/route_switch/DESIGN.md) · [Implementation](../../../experiments/icml2027/route_switch/README.md) · [Generation](joint-generation.json) · [Ordinary text](joint-text.json) · [Public checks](../../../experiments/icml2027/route_results/README.md)

**Decision on the development sample.** The joint switch retained all 235 linked answers recovered by the lexical model and gained 66. Mean additional ordinary-text NLL was 0.0000423 at 4K and zero at 16K. Net original single-key recovery remained 4/40. This meets the three criteria for an independent follow-up. The largest gains concentrate on a familiar indirect lookup pattern. The result does not establish a training gain, a broad language advantage or a long-distance result.

## What changed

On S17 at step 512, a prefix-only signature lookup already decided whether to add the ID reader. The [earlier version](../../../experiments/icml2027/signature_dev/README.md) always gave the neural model the protected pages. The **joint switch** restores the original lexical pair whenever the lookup declines. Accepted queries still use the protected pair and unchanged half-strength ID mixture. No new parameters, threshold tuning or optimization steps were used.

The same 32 linked documents contain 512 questions at 16K with clean earlier prefixes. Each question uses four reveals. The table reconstructs entire outcomes from the two authenticated parent runs. Answer loss uses the correct earlier tokens and weights each answer token equally. It can move in a different direction from exact match.

| S17 variant | Linked exact | First ID correct | Answer NLL | 4K text NLL | 16K text NLL |
|---|---:|---:|---:|---:|---:|
| Lexical neural | 235 | 325 | 3.021955 | 7.062619 | 7.074343 |
| Protected with IDs on every query | 363 | 380 | 1.234384 | 7.078211 | 7.089987 |
| Protected with lookup | 276 | 380 | 1.817339 | 7.070260 | 7.083553 |
| Joint switch | **301** | **388** | 1.906867 | 7.062661 | 7.074343 |

Compared with lexical neural, the joint switch changed exact recovery by **+12.89 percentage points** [10.55, 15.43], first-ID accuracy by +12.30 [10.16, 14.45] and causal answer NLL by −1.11509 [−1.46085, −0.82428] nats per token. Compared with protected lookup, it improved exact match by 4.88 points [3.71, 6.64] while increasing answer NLL by 0.08953 [0.00861, 0.16135]. Always adding the ID reader recovered 62 more linked answers than the joint switch. Its [ordinary-text penalty](SHARED.md#ordinary-text) was also much larger.

| Linked task, 128 each | Lexical | Always | Protected lookup | Joint | Accepted |
|---|---:|---:|---:|---:|---:|
| Span | 122 | 124 | 97 | 122 | 40 |
| Update | 113 | 120 | 115 | 115 | 40 |
| Indirect | 0 | 119 | 64 | 64 | 64 |
| Arithmetic | 0 | 0 | 0 | 0 | 0 |

All 25 additional recoveries over protected lookup came on the span task. Of the 66 gains over lexical neural, 64 came from indirect questions and two from updates. English moved from 119 to 149, Chinese from 116 to 152, each out of 256. Arithmetic remained unsolved. These are overlapping cuts of the same observations.

## Single keys and ordinary language

Of the six presentations of 40 single-key trials, the gate accepted 30 latest-value queries and declined every other presentation. Latest-value exact rose from 4 to 31. With the joint switch, original, removed, unrelated, shifted-source and earlier-query exact were 4, 0, 2, 0 and 4 respectively. Always mixing on protected pages yielded 40 original and zero removed. Net original recovery with the joint switch remained one in English and three in Chinese. These presentations are repeated measures of 40 trials.

The 4K and 16K contexts score 256 positions on the same 256 ordinary documents, balanced across English, Chinese, math and QA. The gate accepted one 4K block and no 16K block among 2,048 per length. Against lexical neural, 4K loss increased by 0.00004230 [0, 0.00012691] and 16K loss was identical on every document. The one mixed suffix was replayed in its original two-row batch. All 12 parent sums matched. Direct one-row execution reproduced all eight selected block sums exactly. No proportional allocation of a document's total loss was needed.

Intervals use 10,000 paired document draws at seed 20261229, stratified by language and task for linked answers, language for keys and domain for text. The linked primary was independently resampled by document index. The two fresh analyses agreed byte for byte within each family. Repeated analysis cannot measure training variability. A zero interval with zero activations does not establish zero population risk. The [earlier sensitivity calculation](../../../experiments/icml2027/activation_risk/README.md) applies only to the mixture with fixed neural pages. A joint switch can change predictions at all 32 positions.

## Execution and limits

**Direct execution passed all 752 comparisons.** The [generation replay](../../../experiments/icml2027/route_switch/EXECUTION.md) ran the joint policy on each clean prefix with the frozen S17 step-512 weights on CPU in BF16. The [direct results](joint-direct.json) confirm the earlier selection of recorded outcomes. For every query both proposed page pairs, the gate decision, selected pair, correctness flags and logical work agreed. The maximum absolute differences in first-ID and causal answer NLL were both zero, below the registered 0.00001-nat tolerance.

| Direct replay | Units | Queries | Accepted | Initial first ID correct | Exact after four reveals | Mismatched queries |
|---|---:|---:|---:|---:|---:|---:|
| Linked | 32 documents | 512 | 144 | 388 | 301 | 0 |
| Single key | 40 trials with six views each | 240 | 30 | 52 | 41 | 0 |

The 41 exact responses cover all single-key views, including interventions. Original net recovery remains 4/40. The first flag scores the initial first-slot prediction. Exact match scores the three or four answer IDs after all four reveals. The two flags can differ in either direction. We cannot verify complete incorrect strings or every logit from these retained measurements.

Each query prepared one bank with three key and three value pages, including the most recent page. Across generation this means 752 index queries, 752 extra pointer lookups, 2,256 key pages, 2,256 value pages, 3,008 reveal rounds and 24,064 output slots. Scoring the 2,959 target IDs used 2,207 additional teacher-forced denoiser calls after the first slot. Keep that scoring work separate from generation. The ordinary mixed suffix used eight index queries, 24 key and 24 value page reads, 16 copy ID page reads and an additional 16 gate ID page reads plus eight visible pages. These are logical counts. No H100 timing or speed claim follows.

Two fresh reviews of the same execution and a third [document-level check](../../../experiments/icml2027/route_results/README.md#check-each-document-in-the-direct-run) returned byte-identical aggregates. The [public check](../../../experiments/icml2027/route_results/release.py) restores the rest of the reviewed result from the pinned parent. Rechecking the same measurement does not add a sample or a training seed.

* Completed packet SHA-256 `c9aec0e22d283899f59eb2f0b05b840e7abbd5a3c33d4d4567c17ab19b8f2ae1`
* Reviewed aggregate SHA-256 `5c39df784de3ec9f7058192338dadd08ee0ae2962a01eb8c59f842f5e8142ad3`
* Direct evidence SHA-256 `5d8f9713d3bad3cc319067a1029b84377fdf1847895f9143e655e3aea86921d1`

The strongest evidence against broad transfer comes from [the earlier placement intervention](../../../experiments/icml2027/position_control/README.md) and poor single-key coverage. Evaluate independent address layouts and unfamiliar formatting before considering any additional training. Keep the fixed 38-arm screen and confirmation seals intact.
