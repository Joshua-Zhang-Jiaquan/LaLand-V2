# Check the base reference before comparing long contexts

[Public file commitments](base.json) · [Offline encoding report](encoding.json) · [Locked comparison](../../../HL.md#locked-comparison) · [Long-panel review](../benchmark_review/README.md)

Use separately encoded inputs for the two models. The original **Qwen base configuration covers 262,144 positions including the continuation**. Its [pinned configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/blob/0f0813072d2358973511097385626f21fcb6d422/config.json) uses the default rotary settings. The [model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) describes a longer extension. At 524,288 positions the comparison would need a separate extension specification, identical source material, a verified loader, numerical and cost checks, and an explicit label for that track. The native comparison stops at the configured limit. The candidate's independent far-distance test at 524,288 stays separate.

## What was verified

The [public Hub revision](https://huggingface.co/api/models/Qwen/Qwen3.5-35B-A3B-Base/revision/0f0813072d2358973511097385626f21fcb6d422?blobs=true) matches the revision already cited in [the tokenizer notes](../../../HL.md). This is a proposed base reference for review. A benchmark custodian still has to lock it independently.

* Downloaded only the public file inventory, [model configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/blob/0f0813072d2358973511097385626f21fcb6d422/config.json), [tokenizer](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/blob/0f0813072d2358973511097385626f21fcb6d422/tokenizer.json), [tokenizer settings](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/blob/0f0813072d2358973511097385626f21fcb6d422/tokenizer_config.json) and [weight index](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/blob/0f0813072d2358973511097385626f21fcb6d422/model.safetensors.index.json). Checked metadata-file sizes and either Git blob identities or LFS SHA-256 values. The index has 1,811 tensor names, 71,903,655,008 declared tensor bytes and 14 distinct weight files. The public file sizes sum to 71,903,877,960 bytes, about 66.97 GiB. This excludes runtime buffers and caches.
* The 14 published weight hashes allow computation of the **expected** snapshot digest using [the local evaluator's file set](../../../laland/hl_reference.py). No weight files were fetched or opened. The expected digest cannot certify any local snapshot. The full offline check below hashes every shard. It also checks the separately pinned tokenizer settings, which the legacy digest omits.
* Both tokenizers share 248,044 contiguous BPE IDs, the merge list and 22 added IDs. Nex explicitly specifies `ignore_merges=false`. The reference omits this field. We compare the remaining settings exactly. The four additional Nex IDs are 248066–248069 and are not marked special. With automatic special tokens disabled, their four literal strings use **1, 1, 1, 1** tokens in Nex and **4, 4, 3, 3** in Qwen. All eight round trips matched. The strings remain private. The models have 248,320 padded rows. The valid output counts are 248,070 for Nex and 248,066 for Qwen.
* Two independent offline tokenizer passes and a third including the Hub record produced identical aggregate files. The check used `tokenizers` 0.22.2. It read no benchmark case, key or checkpoint. These four controlled inputs show a real segmentation difference. Its frequency in natural text is unknown.

## Use the native comparison

[The additional preflight](native.py) checks that the reference is the base track at this revision. It requires separate tokenizer receipts, the same rendered prompt and target digests, the same sampling counts and valid output ranges. The measured lengths may differ. Check the entire prompt plus its reserved continuation in each tokenizer. Never pass Nex IDs directly to the Qwen decoder. If comparing language loss on shared text, retain the original byte boundaries and report total nats per common byte alongside tokenizer-specific metrics. Ordinary per-token perplexity depends on segmentation.

Call `reference_audit.native.preflight_native` with the existing [preflight arguments](../benchmark_review/preflight.py), including the independent `checkpoints` digest, plus `reference_dir` for the verified local snapshot and `nex_tokenizer` for the pinned candidate tokenizer. It invokes the original registry, model, training-review and sampling checks and compares the local file digest with the trusted snapshot. It neither opens cases nor starts scoring. The named function is an explicit entry point. Existing research releases do not import it.

## Reproduce offline

Set `REF` to the directory containing the four original metadata files, `HUB` to the saved revision response with blob records, and `NEX` to the candidate tokenizer. No command below downloads files. Run the last command only when the same directory also holds all 14 authorized shards.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
python -m reference_audit
python -m reference_audit --metadata "$REF" --hub "$HUB" --candidate "$NEX" \
    | cmp - experiments/icml2027/reference_audit/encoding.json
python -m pytest --import-mode=importlib -q experiments/icml2027/reference_audit/tests
python -m reference_audit --metadata "$REF" --candidate "$NEX" --verify-weights
```

The 29 CPU tests use invented payloads and synthetic receipts. They include the export adapter, unaligned streams, padded vocabulary sizes, wrong tracks, changes to the shard set and a one-token context overrun. A missing local snapshot, missing independent registration or unsupported extension blocks the respective comparison.
