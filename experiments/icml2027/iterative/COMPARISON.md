# External comparison for the iterative reader

This offline review targets [Qwen3.5-9B-Base at 68c46c4](https://huggingface.co/Qwen/Qwen3.5-9B-Base/tree/68c46c4b3498877f3ef123c856ecfde50c39f404). The historical 35B comparison retains its original contract. The [source inventory](../benchmarks/README.md) supplies the 20 public suite identities. Its metadata grants no access to cases. Use a separate, independently approved private export and scorer for this track.

## Reference audit

The [public file inventory](https://huggingface.co/api/models/Qwen/Qwen3.5-9B-Base/revision/68c46c4b3498877f3ef123c856ecfde50c39f404?blobs=true) lists four weight shards. The index declares 775 tensors and 19,306,216,416 tensor bytes. During development we checked the public configuration, tokenizer, tokenizer settings and index against the Git blob or LFS identifiers. The tokenizer file matches the [audited BPE](../reference_audit/README.md). On December 30, all four downloaded shards matched their independently pinned sizes and SHA-256 digests. A separate safetensors readback checked all 775 names, shard assignments, shapes, dtypes and tensor byte counts. The files contain 9,653,100,528 BF16 elements and 3,840 FP32 elements. The [verification record](../../../results/icml2027/qualification/qwen9b-snapshot.json) covers checkpoint and tokenizer integrity. With Transformers 5.3.0 the CPU rotary layer returned finite results at every position, and one-position calls matched the last position of each 8,192-position chunk within 1e-6. The maximum squared norm error was below 4e-7 in both modes. Full-model logits, cache parity and benchmark results remain open.

From the repository root, verify a separately staged, immutable local snapshot before scoring.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python scripts/icml2027-qwen9b-audit.py "$REF"
```

Use the original text configuration through 262,144 positions, including output. At 524,288 use a separate instance with `text_config.rope_parameters = rope(524288)` and the runtime cap set to 524,288. The [Qwen extension guidance](https://huggingface.co/Qwen/Qwen3.5-9B#processing-ultra-long-texts) recommends static YaRN factor 2 at this length. Preserve the snapshot unchanged. Verify the effective runtime settings, finite logits and cached versus recomputed decoding on independent synthetic probes at both limits. Keep two independently reviewed receipts. A configuration alone proves no extension quality.

## Custody and private input

See the [synthetic example](tests/test_comparison.py) for the record shapes. Supply independent commitments using `evaluation.decision.digest` on parsed JSON. Never generate the trusted inputs from a received packet during review.

1. Freeze a `qwen9b-v1` lock before measurement. Record both checkpoint identities, deployed parameter counts on a common basis, both tokenizer identities, source inventory, loader and hardware. Bind the prompts, output limits, grading, exclusions, contamination audit and network-disabled isolated HumanEval+ execution by digest. Keep the underlying audited artifacts separately. Bind native and extended validation by checkpoint and loader.
2. For each suite, freeze `panels[suite]` as the digest of the ordered-by-key mapping from case digest to case metadata. Include a global document cluster digest, prompt and target UTF-8 digests, and both tokenizers' total position budgets. Record the exact continuation byte count for text. The controlled 524K panel requires source distance strictly greater than 262,144 in both encodings. Keep natural-suite lengths within native capacity. Freeze each end-to-end workload by digest, including order, prompts, decoding policy and output limits.
3. Call `preflight(lock, registered=plan_digest, folder=ref)`. After separate authorization and evaluation, independently verify all scorer and hardware records. Each role supplies its lock and checkpoint, completion status, scores and timings. A score entry contains the registered case metadata and a value. For text use the sum of causal NLL in nats over the identical continuation. For other suites use audited per-item credit in [0, 1]. Encode each model independently. No prompt, generation or answer text belongs in the review packet.
4. Call `review(lock, results, registered=plan_digest, expected=results_digest, folder=ref)`. The module verifies commitments and computes paired statistics. It cannot authenticate reviewers, inspect hidden artifacts, run a model, execute generated code or release data. Keep all inputs private. Missing or failed roles and incomplete panels remain unresolved. Invalid records raise errors and cannot support a claim.

## Proposed decision rules to freeze before scoring

Average suites equally within each of seven families. Keep native and extended context separate. Language is total nats divided by total target bytes and by ln 2 per domain. Require lower bits per byte in all four domains. Gains favor the candidate. Test positive gains with a one-sided paired randomization test using 10,000 draws, seed 2027 and the plus-one correction. Each document cluster shares a sign across its questions and suites. This assumes exchangeability under the null and independent clusters. It quantifies uncertainty conditional on the two trained checkpoints. Correct across all seven families with Holm at 0.05.

Measure identical hardware and fixed workloads at 262,144 and 524,288 positions, batches 1 and 8. Use total synchronized end-to-end elapsed seconds, median TTFT, p50 and p95 completion latency in seconds and peak aggregate bytes across the GPUs. Report requests per second and GPU-seconds per correct answer, undefined at zero correct answers. Require at least twice the requests per second and no higher peak in **each** cell. The aggregate decision covers these external criteria only. Internal confirmation, causal interventions, independent far-distance validation and review remain separate.
