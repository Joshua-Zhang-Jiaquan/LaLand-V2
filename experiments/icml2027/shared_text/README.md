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

The initial CPU reference attempt was interrupted by shared host memory pressure after two documents. No partial means are reported. The [restartable path](restart.py) now records one loss and its fingerprint per document, writes atomically and verifies the independently retained prefix receipt. It uses the same scoring function as the single-pass path. Keep private outputs outside the repository and save the latest receipt from stderr separately.

```sh
python -B -m shared_text.restart --model Qwen/Qwen3.5-4B --pilot "$PILOT" \
  --primary "$PRIMARY" --base "$BASE" --private "$OUT"
```

To resume the same snapshot and code, add `--receipt "$RECEIPT"`. To regrade the complete response sequence without reopening model weights, also add `--replay`. A stored digest and a successful replay support file integrity. Genuine execution still requires independent provenance.

## Matched measurement after 2,147,483,648 positions

The [4,096-step scores](step-4096.json) use the same causal 4K panel and byte denominators as the early measurement. The restarted CPU run of Qwen3.5-4B reproduced every archived domain result exactly. Regrading the retained reference receipt produced an identical report. Both checks use the same weights and texts.

| Reader | BPB | BPB with copy disabled | Reduction from enabling copy |
|---|---:|---:|---:|
| F1 | 1.59440 | 1.78659 | 0.19219 |
| F2 | 1.58066 | 1.80583 | 0.22517 |
| H1 | 1.73065 | 2.06325 | 0.33260 |
| H2 | 1.77546 | 2.11173 | 0.33627 |
| Qwen3.5-4B | 0.56448 | — | — |

F2 leads F1 by 0.01374 BPB on these texts. Disabling the pointer reverses the order, leaving F2 behind by 0.01924 BPB. Both readers trained with the pointer. This dependency on the readout motivates a closer look at copying and source selection. It does not establish a training benefit from the second read or a gain on unseen text. The primary reference remains ahead by 1.01618 BPB.

Save each reader report as `shared-ARM-4096.json` under the private output directory. Pair them against the checkpoint receipts and a replayed reference with this command.

```sh
python -BS experiments/icml2027/shared_text/compare.py \
  --step 4096 --folder "$OUT" --reference "$REF" \
  --milestones experiments/icml2027/revision_transfer/evidence/through-4096.json
```

## Matched measurement after 3,221,225,472 positions

All five readers scored the same 15,312 response bytes from 16 texts, with 3,840 visible positions followed by 256 next-token predictions per document. The [reader table](step-6144.json) and [paired comparisons](paired-6144.json) use the same four documents per domain. Lower bits per byte is better. The evaluation excludes any chat template. This sample is too small to establish a general benchmark ranking.

| Reader | BPB | BPB without copy | Loss reduction from enabling copy | BPB above Qwen3.5-4B |
|---|---:|---:|---:|---:|
| F1 | 1.46087 | 1.60926 | 0.14838 | 0.89639 |
| F2 | 1.45894 | 1.60628 | 0.14734 | 0.89446 |
| H1 | 1.55709 | 1.76381 | 0.20672 | 0.99261 |
| H2 | 1.58380 | 1.80043 | 0.21663 | 1.01932 |
| Qwen3.5-4B | 0.56448 | — | — | 0 |

The paired F2 minus F1 difference is −0.00193 BPB [−0.01118, 0.01235]. The reader ranking is unresolved here. Disabling copying also leaves the order uncertain at −0.00298 [−0.01298, 0.01097]. With copying enabled, H1 exceeds F2 by 0.09815 BPB [0.06906, 0.11456], and F2 exceeds Qwen3.5-4B by 0.89446 [0.76706, 1.08305]. Training data volume, model size and compute differ from Qwen. Only the evaluation inputs and scoring units are matched.

Each pointwise interval uses 10,000 paired resamples with seed 42. Draw whole documents with replacement separately within each domain, using identical draws for all variants. Recompute total bits divided by total sampled bytes in that domain on every draw, then average the four ratios. The intervals describe sampling of these texts at one training seed. No claim of independent confirmation follows.

For resumable scoring and paired replay use the same single-thread environment. Save the raw directories under `shared-ARM-6144` and `verifiedref-4b` inside `$OUT` for the paired script. Preserve receipts independently. A resumed run also takes `--receipt`. With a complete receipt omit `--checkpoint` for a replay.

```sh
python -B -m shared_text.reader_restart --pilot "$PILOT" --primary "$PRIMARY" --base "$BASE" \
  --checkpoint "$WEIGHTS" --expected "$CHECKPOINT_SHA" --private "$OUT/shared-$ARM-$STEP"
python -B -m shared_text.paired --pilot "$PILOT" --primary "$PRIMARY" --base "$BASE" \
  --folder "$OUT" --step "$STEP" --receipts "$F1" "$F2" "$H1" "$H2"
```

## End of 16K training

At [update 8,834](step-8834.json), F1 reached the lowest reader loss on the same 16 development texts. Its gap above Qwen3.5-4B was **0.82518 bits per byte** [0.68798, 1.01942]. The [paired comparisons](paired-8834.json) place F2 minus F1 at +0.00352 [−0.00735, +0.01561]. The F2 minus F1 estimate changed sign since 6,144. Its interval includes zero at both checkpoints.

| Reader | Bits per byte | Copy disabled | Loss reduction from enabling copy |
|---|---:|---:|---:|
| F1 | 1.38966 | 1.54743 | 0.15776 |
| F2 | 1.39318 | 1.52131 | 0.12813 |
| H1 | 1.45260 | 1.58419 | 0.13159 |
| H2 | 1.47171 | 1.60486 | 0.13315 |
| Qwen3.5-4B | 0.56448 | — | — |

Each reader improved on all 16 texts with its trained pointer enabled. This inference intervention leaves the training history fixed. The reference differs in scale, data and compute. The 4K texts are separate from the [236-document language panel](../revision_transfer/README.md#end-of-16k-at-update-8834). Keep the two comparisons separate.
