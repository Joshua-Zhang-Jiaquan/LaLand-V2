# Same-text development check

Reproduce the [primary reference panel](../qwen4b/README.md) on a cycle-four reader or a locally verified reference. The 236 current training reports have different targets. Never divide those scores by a reference loss from this smaller panel.

The committed sample is 16 unsealed texts, four per domain. Both tokenizers agree exactly on each prefix, suffix and joined string. Use 3,840 prefix tokens, then 256 causal targets, and preserve all 15,312 target bytes. Aggregate nats per domain, divide by log(2) and the corresponding byte count, and average the four domain rates equally. No chat templates, generation, padding truncation or benchmark cases are involved. Keep individual texts and predictions private.

## Early reader check

[Step 128](early.json) contains one CPU BF16 pass on each seed-42 reader at 67,108,864 training positions. The same hidden states are scored with and without the copy head. The intervention retains the sparse and linear content pathways. It cannot isolate the effect of training with a pointer.

| Reader | Bits per byte | With copy head disabled |
|---|---:|---:|
| F1 | 2.47125 | 2.97615 |
| F2 | 2.47494 | 2.98404 |
| H1 | 2.54916 | 3.11528 |
| H2 | 2.53215 | 3.12334 |

On the identical panel, earlier verified CPU BF16 results were [0.56448 for Qwen3.5-4B](../../../results/icml2027/cycle-two/qwen4b-development.json) and [0.54115 for Qwen3.5-4B-Base](../../../results/icml2027/cycle-two/qwen4b-base-development.json). The primary reference remains Qwen3.5-4B. This is a small, reused diagnostic. The gap is substantial. It establishes neither a final model ranking nor hardware efficiency.

## Commands

Use the regular research import paths. Supply a trusted payload digest and the adjacent JSON for each reached checkpoint. The reader reuses the native strict-prefix scorer. The base directory provides the audited base tokenizer. For a reference run the base directory must also contain the corresponding immutable weight snapshot when the chosen model is a Base variant.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
python -B -m shared_text --pilot "$PILOT" --primary "$PRIMARY" --base "$BASE" \
  --checkpoint "$CHECKPOINT" --expected "$SHA256"
python -B -m shared_text --pilot "$PILOT" --primary "$PRIMARY" --base "$NINE" \
  --model Qwen/Qwen3.5-9B-Base
```

The first loader check stopped on mixed parameter dtypes before scoring. Inspection of the verified tensor manifests identified 3,840 FP32 parameters in Gated DeltaNet decay and normalization. The loader now requires those exact names and leaves their precision intact. Other text weights use BF16.

The reference implementation uses one uncached CPU prefill and the full 248,320-column text projection. Grouped-query SDPA runs independently per KV head. The projection uses 32 target rows and up to 8,192 vocabulary columns per product and reassembles all columns before normalization. Qwen3.5-9B-Base has an independent output matrix. The 4B variants tie their output matrix to the embeddings. Keep the visual tower and auxiliary prediction heads out of the text count. Synthetic parity tests do not replace validation against a prior 4B result. Reference execution, cache qualification and H100 comparisons are separate.
