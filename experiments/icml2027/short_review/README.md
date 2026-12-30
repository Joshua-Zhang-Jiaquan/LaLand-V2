# Paired short benchmark review

This CPU reader replays a declared panel of 11 choice and three math suites from the [public source ledger](../benchmarks/README.md). It verifies an independent normalized source inventory, re-renders each display and its isolated answer key, regrades the complete score grid with the [benchmark adapters](../benchmark_adapters/README.md), and reuses the [paired reader](../benchmark_review/README.md) for model checks and sampling. It never loads weights, runs a third-party scorer, executes generated code or contacts a service. Long benchmarks, HumanEval+, serving, causal language loss and registered confirmation gates have separate protocols.

## Commitments and custody

Use one registration for each nomination, training budget basis, track and scoring method. Only an authorized custodian may access any underlying cases. Keep the five commitments below independent of the received packet. Preserve the chronology, storage controls, independent sign-off, source mappings, training review and grader provenance externally. A matching hash establishes consistency with the committed bytes. It cannot verify the actual upstream provenance, wording, contamination, completeness of an externally declared population, Qwen training data, model execution or timing of approval.

1. Before case access, freeze `registered = digest(intent)` and call `preflight.verify_intent`. Use `evaluation.long_context.digest` for JSON commitments. Use the original public comparison with the four private pins omitted and its independently verified development nomination or transfer handoff. Register all internal role variants, the nominated and efficient control names, the reference tokenizer and snapshot, the two distinct Qwen snapshot pins, the track, measurement kind, hardware, fixture status, minimum cluster count, template pins and the source and exclusion counts per suite. `preflight.analysis_id()` binds the local program and its upstream dependencies.
2. Use the shared [training lineage review](../benchmark_review/LINEAGE.md). Derive `checkpoints = preflight.checkpoint_pin(intent, training_review, models)` from separately verified receipts. The training reviewer must bind the actual full-position or predeclared cost-crossing checkpoints, sources and histories for every seed. Verify the original crossing and stage conditions independently. Use the reviewed Qwen model, immutable revision, weights and tokenizer. Preserve this digest outside the benchmark panel so a replacement checkpoint cannot be accepted by updating the panel alone.
3. An independent source reviewer checks the full split, normalization, source IDs, grouping, exclusions, displayed fields and isolated grading targets. Obtain `sources = preflight.source_pin(intent, manifest)` separately from that review. Use [source audit](../source_audit/README.md) for exclusion and overlap evidence. An inventory independently extracted from the original split can detect mistakes in the worker export. Copying the worker's own fields to build the witness defeats this check.
4. Before scoring, commit `locked = digest(panel)` from the locked registry bytes, original prepared receipts for both tokenizers, source descriptors and model roster. Run `preflight.preflight` with the same metadata as the call below, excluding the score evidence and both callbacks. The metadata-only public registry has no release authority.
5. After scoring, the independent reviewer records `expected = digest(evidence)`. Use `benchmark_review.review.cell_id` for each zero-based suite slot, seed, role and batch. Each record binds the grade digest from `benchmark_adapters.compare.grade_cell` and the external scorer receipt byte digest if applicable. Every slot requires batch limits 1 and 8. The Qwen reference has a single shared cell per suite and limit with seed `None`.

The [invented fixture](tests/synthetic.py) gives the full input schema. Supply inert metadata, rejecting duplicate JSON keys at ingress. Model and export receipts follow the existing adapters. Only trusted code supplies the two lazy context managers. The complete metadata and evidence grid is checked before either callback is used.

```python
from short_review.review import review

report = review(
    intent, registered=registered, upstream=upstream, handoff=handoff,
    panel=panel, locked=locked, registry=registry_bytes,
    checkpoints=checkpoints, sources=sources, evidence=evidence,
    expected=expected, open_sources=open_normalized_split, reader=open_cell,
)
```

## Cases and denominators

Use one full export per suite in `preflight.SUITES` order. Each variant has its suite ID as task and language `zh` for C-Eval, CMMLU and CMATH or `en` otherwise. A task covering multiple subjects includes all subjects and uses the item mean. Apply the ledger's split and native count where present. CMMLU and CMATH require independent native count attestations. C-Eval's `val` result is validation. MATH-500 always requires all 500 questions of its own revision. Declare `coverage="full_split"` for zero exclusions in every suite or `"declared_subset"` for any exclusions. A filtered result describes only the declared subset.

`open_sources(suite)` yields a restricted iterable of canonical JSON lines as bytes, once per suite. Preserve original order and include every upstream item exactly once. Canonical lines use `benchmark_adapters.render.canonical(row) + b"\n"`. Each included record has `source_id, cluster, fields, answer` using the [adapter conventions](../benchmark_adapters/README.md). Each exclusion has only `source_id, cluster, exclusion`, with an independently reviewed SHA-256 reason commitment. Report counts separately. Identical prompts require identical reference keys and the same sampling unit within a suite. A source ID must remain unique even when multiple questions share a cluster.

Each entry of `panel["sources"]` supplies three SHA-256 byte digests. Hash the concatenated canonical lines for each stream in order.

| Field | Material |
|---|---|
| `inventory` | Every row projected to `[source_id, cluster]` |
| `cases` | Complete included rows |
| `exclusions` | Complete excluded rows, also bound by the registry's `exclusions_sha256` |

The reader regenerates the exact request and target streams in memory and checks both digests against all tokenizer receipts. It then calls `reader(slot, seed, role, batch)` for a mapping with `prediction` and optional `official_bytes`. The reader reuses only that verified suite's request and target streams for each grade. Internal choices use the first minimum summed NLL over literal labels. External choice credits must agree item by item. For math, normalized literal matching and externally supplied answer extraction can differ. The reviewer checks generation stops and requires identical answers to the same question to receive identical external credit. It records how often external credit differs from literal matching. Official scorer execution and environment authentication remain independent responsibilities.

## Interpretation and CPU verification

The base track compares original internal weights with `Qwen/Qwen3.5-35B-A3B-Base`. The post track compares new internal weights sharing a post-training protocol, data and token budget with `Qwen/Qwen3.5-35B-A3B`. The common post-training recipe applies to the internal models alone. This external reference has its own training history. Matching covers only the internal pretraining runs. The clock is trainer H100-hours or full scheduled positions. The role names do not establish architectural validity on their own.

Each suite reports native, excluded, evaluated and independent cluster counts, full-credit counts, credit sums and item-weighted means. Count arrays follow the training seed order and contain one element for the shared reference. A partial math credit contributes to the mean while leaving the full-credit count unchanged. Candidate-minus-comparator intervals use 10,000 paired bootstrap draws with seed 2027. Resample training seeds and whole document clusters with shared draws across models and batches, recomputing the question denominator in each draw. Single-seed intervals condition on that trained pair. Results are descriptive and pointwise. Suites can share material, so the reader reports them individually. There is no aggregate win, significance decision or promotion. Inspect even the aggregate output for disclosure risk before publication.

Run from an integrated checkout with the pinned public dependencies. All test records are invented. Most fixtures score six generated rows and explicitly mark the other ledger positions as synthetic exclusions. The MATH-500 fixture uses 500 generated rows.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MALLOC_ARENA_MAX=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q -p no:cacheprovider experiments/icml2027/short_review/tests
```
