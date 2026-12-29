# Offline benchmark adapters

[Source ledger](../benchmarks/README.md) · [Frozen model interface](../evaluation/BENCHMARKS.md)

These adapters define an internal zero-shot comparison for the 20 pinned suites. The only bundled inputs are the public version ledger and invented fixtures. No network call, task discovery, third-party scorer execution or benchmark launch is provided. The metadata-only ledger cannot authorize a run.

## Independent export preparation

The custodian supplies one normalized stream per task, language and native budget. Each row has an opaque source ID, independent sampling unit, display fields and an isolated grading key. Repeated questions derived from one source belong to the same sampling unit. Preserve the native choice order. Freeze the upstream normalization and prompt recipe under the variant's template digest.

| Suite | Display fields | Isolated key |
|---|---|---|
| RULER, LongBench | Complete generator or task-specific prompt, unchanged | List of acceptable answers |
| LongBench v2 | Context, question, four options | One target letter in a list |
| BABILong, NoLiMa | Context and question | List of acceptable answers |
| HellaSwag | Context and four endings under options | Zero-based index |
| ARC Easy, ARC Challenge, MMLU, MMLU-Pro, C-Eval, CMMLU, OpenBookQA | Question and options | Zero-based index |
| PIQA | Goal and two options | Zero-based index |
| WinoGrande | Sentence with one blank and two options | Zero-based index |
| BoolQ | Passage and question | Index into no, yes |
| GSM8K, MATH-500, CMATH | Problem | List of acceptable answers |
| HumanEval+ | Complete generation prompt, unchanged | None, tests remain isolated |

Only allowlisted display fields reach the renderer. A custodian must still check the content of these fields for contamination and unintended solutions. Changing keys or source identifiers cannot change the prompt, case fingerprint or sampling seed. Each request ID uses the template digest and ordinal. The mapping from displayed ID to source ID is private.

The choice protocol appends a literal ASCII space and an uppercase label to the rendered prompt. It sums conditional token losses. A tie selects the first label in source order. Every label must preserve the full prompt token prefix. MMLU-Pro and C-Eval require one token per label. C-Eval remains a validation result. LongBench v2 keeps the pinned generation mode even though it displays options.

Use render.Variant and export.prepare with a separately authenticated tokenizer and two fresh, distinct private binary streams. Keep prompts and targets under different access controls. Discard both on any failure. The receipt records actual prompt bounds, the native prompt cap through the template, and total capacity including the entire generation allowance or longest continuation. The adapter never shortens a prompt to fit. Unsupported model and budget combinations remain unavailable. Training at a given length does not extend a suite's native coverage.

## Independent lock and scoring

An external authority must review both streams and commit a complete version-1 locked registry. Pass its independently obtained digest to protocol.verify_release. The adapter reuses evaluation.benchmark.export_pin and additionally verifies the complete source ledger, split, count, template, scorer and per-tokenizer capacity. The protocol object binds these fields.

- The name is internal-zero-shot-v1. Ledger, track, targets_sha256 and clusters identify the source metadata, base or post comparison and hidden key stream.
- Source_rows and excluded_rows account for every upstream item. Keep the original dataset-card count in the protocol's source_rows where available. The resolved count covers the evaluated subset. Report every exclusion. MATH-500 requires all 500 items from the correct revision.
- Selection, contamination, exclusions, scorer environment, scorer config and grading rules each require an independent SHA-256 commitment. The keys are listed in protocol.ARCHIVE_DIGESTS.
- Encoders maps each verified tokenizer digest to the six measured fields in protocol.ENCODER_FIELDS. All models receive the same rendered bytes. Recheck each tokenizer independently.
- HumanEval+ additionally binds the digest of a separately audited isolated runner. This package never executes generated code.

The independent model worker consumes only the request stream through evaluation.benchmark.predict_export after authorization. The grader separately receives the immutable prediction record and both private streams. protocol.private_credits checks the complete item inventory and recomputes literal-label decisions from all scores. For generated answers it provides only a strict normalized exact-match diagnostic, folding Unicode compatibility forms and whitespace. It gives no partial credit, symbolic equivalence or summary overlap. Official metrics require the original pinned task configuration, complete scorer environment, reviewed receipt and evaluation.benchmark.import_scores. Keep internal diagnostics and official metrics separate.

## Reproduction

Run the synthetic tests from a checkout containing the source ledger and the frozen evaluation package.

    PYTHONPATH=experiments/icml2027:experiments/hl-block200:. OMP_NUM_THREADS=1 python -m pytest -q experiments/icml2027/benchmark_adapters/tests

The examples include a fabricated full-capacity sequence and synthetic labels. No number from these tests is a benchmark score.
