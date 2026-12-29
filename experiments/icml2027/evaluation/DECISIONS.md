# Paired scientific review

`evaluation.decision.review(comparisons, lock=..., expected_sha256=..., manifest=..., secondary=...)` checks private records in memory. It has no dataset, job or publication access. The caller supplies independently verified receipts after release authorization. The output keeps separate evidence flags for human review. It cannot promote a model, unlock a split or authorize a submission.

## Preregistration and identities

Freeze these items before confirmation.

- The independent data audit, tokenizer, paired 16K four-domain language inventory, [controlled memory manifest](LONG_CONTEXT.md), and analysis implementation.
- The control and candidate configuration digests, full training inventory and prospective sample order by seed. Use one order per seed with matched prefixes across arms, including at unequal checkpoint steps.
- The primary GPU-hours comparison, common exposure bands within every stage, and the rule for choosing checkpoints using cost records alone. Declare the secondary hypothesis family before collecting results.

The canonical JSON lock uses protocol `paired-v1`, stage `confirmation` or `transfer`, SHA-256 fields `candidate`, `control`, `inventory`, `language` and `memory`, a strictly increasing list `bands` from 0 through 1, `hour_tolerance` of at most 0.02 and the `secondary` family list. Compare its canonical digest to a separately frozen commitment. The controlled manifest identity must match the lock. Evaluation and checkpoint receipts remain private.

## Paired input

`comparisons` contains `positions` and `gpu_hours` lists, each ordered by seed. Confirmation uses 42, 43 and 44. Transfer uses 45. Each pair contains the seed and two entries named `candidate` and `control`. Both entries provide the lock digest in `protocol`, the `checkpoint` digest, the confirmation split, training receipts and the following paired observations.

- `language` has domain, source, family, suffix, span, tokens, bytes, short metrics and long metrics on each document. All arms and seeds must match the same inventory. The primary suffix contains 256 tokens with 16,384 positions in the full context and 4,096 in the short context. `language_inventory` commits only to case identities and dimensions.
- `memory` has the complete set of 2,000 controlled observations from `long_context.evaluate_trial`. Missing documents, mixed prompts and incomplete distance strata invalidate a comparison. Each observation pairs the intact and removed answer on the same case.
- `training` contains SHA-256 commitments for checkpoint, variant, inventory, order and cost trace. Scalar fields are seed, decoder, rounds, world, precision, completed step, positions, aggregate H100 hours, unique parameter count and independently measured executed FLOPs. Exact field names and scalar examples appear in `tests/test_decision.py`.

Match actual training hours within 2% of the lower measurement. Recover exposure from the global schedule, including the width adjustment. Require the same stage and registered within-stage band. At an interior boundary the next band begins. The final band includes its upper endpoint. Report each stage's position delta, both GPU-hour measurements, parameter and executed FLOP differences. The independent equal-position comparison requires 10B positions in each arm. The parameter difference is limited to 2% of the smaller model. The two comparisons must refer to the same underlying runs.

## Statistical checks

At each bootstrap draw, sample training seeds with replacement and sample documents with replacement within each stratum. The same document draws apply to every sampled seed and both models. This preserves dependence from repeated evaluation of a common panel. Each domain receives equal weight for causal loss. Memory strata use language, context length and distance bin. The 10,000 paired draws use seed 2027 and percentile 95% intervals. Three training seeds leave substantial uncertainty about seed variation. The transfer interval measures document variation only.

- Relative causal gain equals one minus candidate mean NLL divided by control mean NLL. Require at least 0.5%.
- Net exact is intact accuracy minus removed accuracy. Require at least five percentage points of paired improvement.
- Require positive lower bounds and positive gains for both outcomes in at least two of three confirmation seeds. Show individual seed changes.
- Limit short-context relative regression to 2% per domain. Evaluate causal NLL and include masked CE when both decoders use diffusion.
- Report 70% region recall and 20% net recovery thresholds separately by language. Require a positive lower bound for candidate net recovery on the dedicated 100 cases per language whose gaps exceed 262,144. Also report the paired gain there.
- Use Holm correction on the entire registered secondary family. Missing secondary p-values remain pending. A subset of the family is rejected.

Inspect serving results independently, including the 1.30× comparison at both batch sizes. A favorable quality measurement alone cannot establish the serving or transfer result.
