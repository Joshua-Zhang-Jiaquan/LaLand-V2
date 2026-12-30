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

The independent model worker consumes only the request stream through execution.predict_candidate after authorization. The grader separately receives the immutable prediction record and both private streams. protocol.private_credits checks the complete item inventory and recomputes literal-label decisions from all scores. For generated answers it provides only a strict normalized exact-match diagnostic, folding Unicode compatibility forms and whitespace. It gives no partial credit, symbolic equivalence or summary overlap. Official metrics require the original pinned task configuration, complete scorer environment, reviewed receipt and compare.grade_cell. Keep internal diagnostics and official metrics separate.

## Timing and receipt boundaries

For model execution, supply the locked variant, prepared record, registry and independent digest, verified encoder, its exact `tokenizer_bytes`, prompt-only stream and requested batch limit. Use `execution.predict_candidate` with the reviewed model and track identity, or `reference.predict_reference` with the authenticated reference and snapshot. Both rebuild the tokenizer after checking its bytes. Use a CPU fixture only for synthetic tests. Live internal inference runs on one H100 with BF16 autocast. The reference may span several H100s on the same worker.

Both workers synchronize before the first input transfer and after the last result has become a CPU answer. Their common clock includes scoring or generation, output transfer, choice selection and decoding. Tokenization, grouping, envelope construction and scoring against reference answers are outside it. Internal generation records first-block latency. The reference supplies no first-token timing. Each live receipt must attest the scope `encoded-host-rows-through-decoded-host-answers-v1` and the participating device count.

Use `compare.grade_cell` for both official and internal scores. Each request must match its prediction. A choice must equal the earliest minimum among finite nonnegative losses. A generated answer must consume the budget or stop at EOS. Zero content tokens require empty output. A consistent receipt digest can still cover a malformed worker result, so these checks precede acceptance of external credits, including isolated code results. They cannot establish the correctness of a scorer or sandbox.

Only the graded cell supplies a comparable cost. For example, two batches lasting 0.5 and 1 second on three devices consume 4.5 GPU-seconds. Three full-credit answers therefore cost 1.5 GPU-seconds each. A previously frozen receipt reader is used only to verify the external receipt and recover its official metrics. Its one-device timing is unsuitable for reporting and is discarded.

## Reproduction

Run the synthetic tests from a checkout containing the source ledger and the frozen evaluation package.

    PYTHONPATH=experiments/icml2027:experiments/hl-block200:. OMP_NUM_THREADS=1 python -m pytest -q experiments/icml2027/benchmark_adapters/tests

The examples include a fabricated full-capacity sequence and synthetic labels. No number from these tests is a benchmark score.

## Model and comparison identities

Use the same authorization process for a candidate, the strongest predeclared efficient comparator and an external reference. The candidate and trained internal controls use execution.predict_candidate. Available internal comparator roles are dense, window, linear, sparse, hybrid and single_pass. The internal role names are labels for independently verified training receipts. Check the actual family and decoder against those receipts before locking them.

The external reference uses the [text-only reference protocol](../../../HL.md#locked-comparison) with the same prompt bytes as the candidate. Its tokenizer, vocabulary, EOS and capacity must be separately verified. The release protocol additionally supplies references and reference_tokenizer_sha256.

| Track | Approved external model | Internal checkpoint requirement |
|---|---|---|
| Base | Qwen/Qwen3.5-35B-A3B-Base | Original training checkpoints |
| Post | Qwen/Qwen3.5-35B-A3B | Distinct verified base checkpoints with common post-training data, token budget and protocol |

The evaluation host must independently authenticate the immutable snapshot revision, weight and tokenizer hashes using the local reference loader. Load only safetensors from that local snapshot, with remote code disabled. Feed its verified Reference object and matching model, revision and checkpoint receipt to reference.predict_reference. It never receives the grade stream. The adapter verifies the release, pin and execution devices. It accepts a CPU double only with an explicit fixture flag. For live runs, every parameter must reside on the pinned BF16 H100 deployment. A single-label forward pass is shared when possible. Multi-token alternatives replay the full clean prefix and earlier label tokens, charging the additional work. Generation stops at EOS or the declared limit. The existing reference decoder returns the complete answer, so reference time to first token remains unavailable.

### Independent scoring

For each role and batch limit of one or eight, a separate scorer calls compare.grade_cell. Provide fresh read-only handles to the two committed private streams and the verified prediction. For official scoring additionally provide the external scorer receipt and its independently attested digest. Bind the target stream, scorer environment, task config and grading rules in that receipt. Validate any HumanEval+ runner separately. The external normalized credits and official aggregate scores remain separate fields. Never label the internal exact-match check as an official score.

### Paired review

Freeze one paired-export-v1 plan for every suite variant, exposure basis and track. Each plan includes registry and export digests, suite, device, fixture flag, kind, roles, designated efficient role, basis and stage bands. The basis is either positions or gpu_hours. Each internal role binds its checkpoint, tokenizer, training receipt and any post-training receipt. The qwen role binds its verified snapshot record and tokenizer. The tests contain complete fabricated plans.

Pass compare.review the precommitted plan digest and independently verified graded-cell digests, keyed by role and batch. All evidence digests use evaluation.long_context.digest. Keep the input records private. The reviewer requires paired inventory and training identity for each internal baseline. It reports missing runs, changes in generated text between batches and paired differences in normalized score. Positive differences favor the candidate. The 10,000 paired bootstrap draws use seed 2027 and preserve every repeated question from one source. Intervals require at least two independent sampling units. The review does not pool heterogeneous tasks, authorize a comparison from a subset or infer training-budget equivalence for the external model.

The timing summaries weight each real request by its batch's completion time and charge all participating accelerators. Report requested and observed batch sizes together. GPU time per complete success remains unavailable when no item succeeds. CPU fixture summaries carry no accelerator performance. These mixed-length timings cannot replace the [matched full-grid serving check](../evaluation/SERVING.md) for the 1.30 times cost criterion. Apply each predeclared quality, domain, latency and serving rule independently before interpreting a comparison. No external quality or efficiency claim follows from the synthetic checks.
