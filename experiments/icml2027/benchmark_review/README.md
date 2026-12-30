# Offline review of paired long-context benchmark panels

The [benchmark adapters](../benchmark_adapters/README.md) check one export at a time. This reader checks a whole predeclared grid of tasks, languages, native prompt caps, models and training seeds for **one** of RULER, LongBench, LongBench v2, BABILong or NoLiMa. Run each suite, matching basis, scoring method and base/post track separately. The output is a diagnostic. Keep the registered [confirmation](../confirmation/README.md) endpoints, Holm family, far-distance recovery and serving tests separate.

## Custody and replay

Four independent commitments are required for the `paired-long-review-v2` protocol. Keep them outside the packet. Independently approve each transition and retain dated evidence of selection, checkpoint lineage, data exclusion, release authorization and scorer provenance. A digest establishes integrity relative to an existing record. It cannot authenticate a reviewer, time of approval, private source mapping or permission to read a panel.

1. Before case access, freeze the benchmark intent with `registered = digest(intent)`. Use `evaluation.long_context.digest` on inert JSON throughout, except for byte digests of registry, prompt, key and official scorer artifacts. Call `preflight.verify_intent` using the upstream case-free comparison proposal and the handoff. Omit the four fields in `confirmation.contract.PRIVATE_PINS` from the upstream proposal. Supply the development `confirmation.selection.score` result for confirmation or the independent transfer decision for transfer. Both must match the registered pair and earlier commitments.
2. Follow the [training lineage review](LINEAGE.md) before preparing the panel. Record `checkpoints = preflight.checkpoint_pin(intent, training_review, models)` using the independently approved training histories, the reference and each model receipt. This is the [same commitment used by short benchmarks](../short_review/README.md). The predeclared basis, base or post track and upstream proposal must agree. Keep this digest separate from the exports and scoring records. Recomputing it from the submitted panel would allow a changed checkpoint to approve itself.
3. After independent authorization, the custodian prepares the private exports and a separate registry with state `locked`. Freeze the entire panel with `locked = digest(panel)` before scoring. Check the selected checkpoints against the authenticated training review, including the cost crossing or terminal receipt for each seed. Bind the digest of that review as `training_review`. Call `preflight.preflight` to check all model and export metadata. No case reader is accepted by either preflight routine.
4. After measurement, an independent scorer verifies every cell using `benchmark_adapters.compare.grade_cell`. Store its canonical digest and the independent official scorer byte digest if applicable. Commit the complete score inventory with `expected = digest(evidence)`. The replay call checks all four commitments, the source pins, both tokenizer receipts, every required cell and the complete rectangular grid before invoking any reader.

The public source ledger provides version metadata only. Neither this package nor any test unlocks a registry, fetches task data, loads a model, executes benchmark scripts or dispatches work. The trusted custodian supplies a local, lazy context manager. It must keep requests, keys and predictions closed until invoked. Never import a reader selected by an untrusted packet. Keep all inputs, intermediate scores, errors and custody records private.

```python
from benchmark_review.review import review

aggregate = review(
    intent, registered=registered, upstream=upstream, handoff=handoff,
    panel=panel, locked=locked, registry=registry_bytes,
    checkpoints=checkpoints, evidence=evidence, expected=expected, reader=open_cell,
)
```

The [fabricated fixture](tests/synthetic.py) constructs the full schema for each stage.

- The intent records `protocol`, `analysis` from `preflight.analysis_id()`, the `upstream` intent digest, suite, track, scoring kind, hardware and fixture status, basis, reference snapshot and tokenizer, the shared post-training protocol, data and token count for a post track, control roles mapped to variant digests, nominated and efficient roles, minimum cluster count, pairing rule, ascending caps and ordered strata. A stratum supplies task, language and upstream template digest. The same ordered cap grid applies to each stratum. Use at least two independent units for an interval and choose any higher disclosure minimum before measurement.
- Panel fields are `intent`, `registry`, `training_review`, `models`, `exports` and `sampling`. Model records follow the adapter's paired-export plan keyed by training seed. The role roster includes candidate, Qwen, the selected single-pass control, the efficient control and any additional registered controls. Their base receipts include run IDs and source digests. Exports are ordered by stratum, then ascending cap. Each slot maps tokenizer digest to its prepared receipt.
- Each private sampling commitment is `digest({digest(source_id): [digest(cluster), digest(references)] for ...})` over the slot's custodial keys. Source IDs must be unique in the export and stable across paired lengths. Use globally consistent cluster IDs. Never include the map in the metadata. The grader reconstructs it from the authenticated key stream and checks the commitment during replay.
- Evidence contains `panel=locked` and `cells` keyed by `review.cell_id(slot, seed, role, batch)`. A value has `grade_sha256` and `official_sha256`, with the latter null for internal exact match. Slots are zero-based. The reader receives these four arguments and yields a dictionary containing `prediction`, fresh byte iterators `requests` and `targets`, plus `official_bytes` for external grades. Use one external reference per slot and batch with seed `None`, shared across training seeds. Both batch limits 1 and 8 are required.

## Estimand and limits

Each task score is the mean per-question credit. A repeated document carries all its questions in a draw, with the denominator recomputed. Average tasks equally within language, then languages equally within suite. Use 10,000 percentile bootstrap draws with random seed 2027. Resample training seeds as paired units, sharing the same draw across all comparisons. Within each task and language, resample independent document clusters and share their multiplicities across seeds, roles and batch limits. A single transfer seed yields document uncertainty conditional on that trained pair.

- `same_sources` requires identical source, target and cluster maps across caps. Shared draws support a paired change in gain between the largest and smallest caps.
- `disjoint` requires disjoint sources and clusters at each cap. Its change in gain compares different populations. It cannot isolate a within-document context effect. Different tasks and languages require disjoint sources and clusters in either design. A partially overlapping design needs a separately registered analysis.
- A gain is candidate minus comparator. Positive values favor the candidate. The reported bounds are descriptive pointwise intervals. Prompt caps are upper bounds, so they cannot establish actual prompt length or evidence distance. Batch labels denote requested limits. Changes in generated answers across batch limits remain visible as role flags.
- Internal literal answer matching and independently scored normalized credit remain separate. The reviewer drops arbitrary official metric keys, prompts, task names, source and cluster IDs, hashes, predictions, private timings and checkpoint names. Retain the raw official score receipt for separate verification. Inspect all aggregate outputs for disclosure risk before publication. Aggregation alone offers no formal privacy guarantee.

## Synthetic verification

From the repository root with the public dependency packages present, run

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider \
  experiments/icml2027/benchmark_review/tests \
  experiments/icml2027/benchmark_adapters/tests \
  experiments/icml2027/confirmation/tests \
  experiments/icml2027/evaluation/tests/test_benchmark.py \
  experiments/icml2027/evaluation/tests/test_decision.py
```

These tests use invented data and CPU fixtures. No model performance follows from them.

For the proposed Qwen base reference, use the [additional native preflight](../reference_audit/README.md). It checks the candidate and reference tokenizer receipts separately and verifies all local weight files before returning a reviewed plan. The maximum native Qwen budget is 262,144 positions including any reserved answer. Treat an extended context configuration as a separate comparison.
