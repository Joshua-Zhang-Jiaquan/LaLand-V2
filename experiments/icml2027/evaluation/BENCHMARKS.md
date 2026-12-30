# Locked export adapter

`evaluation.benchmark` accepts an authorized binary JSONL stream after protocol lock. It performs no network access, discovers no datasets and starts no jobs. Test fixtures contain only synthetic labels and prompts.

## Which interface to use

The original predictor and receipt parser below are frozen dependencies of earlier development replays. Their single-device timing scope excludes input transfer and answer decoding. The receipt parser alone assumes one accelerator and cannot recheck decisions without request bytes. Use the [current execution and grading interface](../benchmark_adapters/README.md#timing-and-receipt-boundaries) for all comparisons, including reference scores.

## Inputs

The registry is pinned by SHA-256. Each suite in `suites` has an `id`, HTTPS dataset and scorer repository references with full immutable revisions, a scorer entrypoint, split, prediction mode, count and SHA-256 commitments for the rendered template, export and scorer. A suite can also provide an `exports` list whose entries inherit its defaults. Select exactly one export by its digest. Incomplete or ambiguous entries are ineligible.

| Type | Required protocol |
| --- | --- |
| Choice | Explicit sum or mean continuation NLL. MMLU-Pro and C-Eval require single-token labels and limit one. |
| Generation | Greedy decoding with an explicit output-token limit and the approved EOS ID. |
| Isolated code | HumanEval+ only. Hand off to a separately audited, digest-pinned isolated runner. |

The adapter supports RULER, LongBench, LongBench v2, BABILong, NoLiMa, HellaSwag, ARC Easy, ARC Challenge, PIQA, WinoGrande, MMLU, MMLU-Pro, C-Eval, CMMLU, GSM8K, MATH-500, CMATH, BoolQ, OpenBookQA and HumanEval+. It requires the exact 500-item MATH-500 export. Support for a data format establishes neither availability nor a benchmark score.

Each row needs a unique ID, canonical suite ID and rendered prompt. Choice rows carry literal continuations including any whitespace. Their joint tokenization must preserve the complete prompt token prefix. References, answers and all other grading fields are excluded from model requests and random seeds. Requests are bucketed by actual length with no artificial padding. The reported batch limit and observed batch sizes remain separate. The adapter fails if the prompt and declared output would exceed the model limit.

## Evidence flow

1. The caller supplies `predict_export` with a verified model, registry bytes and digest, suite, export digest, template bytes, authorized binary stream, tokenizer bytes, track identity, batch and EOS. Keep the predictions, prompt fingerprints, raw scores and timings private. Base and audited post-training tracks remain distinct.
2. The authorized independent scorer consumes the private predictions and references. No adapter executes scorer entrypoints from the registry. No generated program runs on the host.
3. `import_scores` checks the separately committed receipt against the prediction, export, scorer and full revision. It requires a complete unique item inventory, standardized per-case credits from zero through one and official aggregate metrics. HumanEval+ additionally requires a matching isolated runner digest, no network, read-only filesystem and non-root execution. Attestations require independent verification.
4. Publish only reviewed aggregates. Mean normalized credit is separate from the official score. Per-full-credit GPU time is unavailable on CPU or when no item receives full credit.

Follow the [locked model comparison](../../../HL.md#locked-comparison) for independent Qwen identities, reference timing, post-training provenance and track decisions. The model-side adapter does not establish a Qwen comparison by itself.

Registry state `metadata-only` cannot authorize evaluation. Finalize the release state as `locked`, provide each exact export count and verify any `expected_rows` constraints. A choice task can declare zero generated tokens. The MMLU-Pro and C-Eval checks independently require precisely one token per continuation even when the generation limit is zero.
