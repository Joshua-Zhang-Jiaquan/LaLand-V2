# Synthetic Qwen cache checks

This offline probe checks the text path and output head of one pinned reference. It accepts [Qwen3.5-9B-Base](../iterative/COMPARISON.md) or the [separate Qwen3.5-4B primary reference](../qwen4b/README.md). Their snapshots, assigned vocabularies and receipts stay distinct. It reads no training or benchmark cases. A successful check establishes numerical agreement on synthetic inputs only. Long-distance recall, quality, serving performance and permission to open a panel require independent evidence.

## What runs

1. Reuse the model's frozen verifier to check metadata, tokenizer, index and all shards. Load the complete BF16 language path with its original output projection. Keep native settings at 262,144 positions. Construct a separate process with static YaRN factor two at 524,288. Check the effective configuration. The two tiers use distinct deterministic streams of ordinary IDs.
2. Compare a 258-position uncached pass against two 128-position prefills and two one-token updates. Check logits after positions 129, 256, 257 and 258.
3. For length *N*, prefill up to *N* − 2 in chunks of at most 2,048, followed by two individual updates. Discard that cache. Recompute from position zero using chunks of at most 1,536 and a multi-token final block. Compare rows 2,049, *N* − 2, *N* − 1 and *N*. Both long passes build their own KV and recurrent history. They share a chunk adapter, so a shared implementation bug could escape this comparison.
4. Check every vocabulary logit for finiteness on both passes in 128-row projection tiles. On sampled rows require maximum absolute difference ≤ 0.5 and maximum row RMS difference ≤ 0.05 across the full projection. On assigned IDs require total variation ≤ 0.02 and the same greedy decision at every sampled row. These are prospective BF16 tolerances. A mismatch holds validation.

Transformers 5.3.0 uses the old convolution and recurrent states only in its one-token Gated DeltaNet path. A multi-token continuation silently restarts these states. The [adapter](runtime.py) carries both through the original chunk kernel and restores each instance's functions on exit. Use one request and one private model per process. Any change of backend or adapter requires another check.

## Execution and review

Use a pre-staged immutable snapshot, an existing private output directory and an allocated GPU. The module never requests resources. It uses one visible device, FlashAttention 2 with lower-right causal masking, and Transformers 5.3.0. Logit memory is tiled, while full-attention K/V storage grows with context. The initial resident-memory check excludes temporaries and cannot guarantee fit.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
MODEL=Qwen/Qwen3.5-9B-Base
python -m reference_probe --loader
python -m reference_probe --model "$MODEL" --folder "$REF" --cap 262144 --out "$OUT/native.json"
python -m reference_probe --model "$MODEL" --folder "$REF" --cap 524288 --out "$OUT/extended.json"
```

Record the loader digest before measurement. Adding `--positions 4096` produces only a partial diagnostic. Files use exclusive creation and mode 0600. Independently witness each printed SHA-256 over the compact JSON file. Preserve the charges of all attempts. A partial, truncated, unsupported, failed, out-of-memory or mismatched run cannot enter a comparison.

For each reference, use `reference_probe.protocol.validation(records, expected=pins, model=model, registered_loader=loader_sha)` before freezing the comparison. Key both the parsed records and independently reviewed digest map by the strings `"262144"` and `"524288"`. Bind the returned mapping as `lock["validation"]` and the same precommitted loader digest as `lock["loader"]`. The comparison must use that loader. Review the environment and software identities separately. The digests prove consistency, and reviewer custody establishes provenance.

## CPU tests

```sh
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider --import-mode=importlib \
  experiments/icml2027/reference_probe/tests
```

The tests use invented receipts, tiny generated tensors and a randomly initialized two-layer fixture. They exercise both rotary settings, tied and separate heads, a hidden nonfinite row, cache reset and truncation, kernel restoration, output protection and both existing comparison preflights. The miniature fixture requires Transformers 5.3.0. No full-length checkpoint result follows from these tests.
