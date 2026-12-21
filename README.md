# LaLand-V2

A PyTorch research implementation of the [LaLanD-Muir v2 design and Nex-N3 curriculum](https://chatgpt.com/share/6b29069b-c560-83ee-b16a-599a4c00fff1). The [original runbook configuration](laland/recipe.json) defines the 998,871,202-parameter model and 29,999,759,360 student input positions. The repository includes no pretrained weights or Nex-N3 records.

## Try the entire pipeline offline

Use Python 3.11+ with a PyTorch build for your hardware. The `hub` extra installs Parquet and Hugging Face support. From the checkout root, use fresh output directories for each run.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hub,test]'
python -m pytest -q
python -m laland.fixture --out runs/demo-data
python -m laland.train --size tiny --data runs/demo-data --out runs/demo --verify-data
python -m laland.evaluate --data runs/demo-data --checkpoint runs/demo/step-00006.pt \
  --out runs/demo/eval.json --length 1024 --trials 20 --batch 1 8
```

This generates artificial bilingual records, trains a 512-ID tokenizer, takes six optimizer steps across A–E, and evaluates the saved checkpoint. Both branches of B execute. The fixture creates all eleven source schemas and uses English and Chinese web examples for its short training schedule. Its metrics only test execution. The trainer rejects fixture data for the pilot and 1B presets.

```sh
python -m laland.audit
python -m laland.audit --smoke 1b
python -m laland.audit --capacity
```

The first command counts model tensors on the meta device. The second runs a short random-input BF16 forward and backward pass with real weights and requires several GB of memory. The capacity check uses reduced widths and the full archive sizes. It streams 1,048,576 tokens through the network and tests FIFO eviction after another 640 tokens. Retrieval quality needs separate evaluation.

## Architecture

| Module | Implementation | Parameters |
|---|---|---:|
| Tied 65,536-token embedding and causal backbone | 32 × 1,536 with 12 heads of width 128 and GELU width 5,120 | 957,286,272 |
| Frozen PCA probes | Eight heads of layer 27, 24 probe columns | 286,720 |
| Compressed history | One routing query, eight read queries, tied value codec | 917,504 |
| Continuous denoiser | Four alternating forward/reverse Muir layers, width 512 | 17,711,632 |
| Parallel decoder | Three causal Muir layers, width 768, tied bridge | 22,669,074 |

[Static-gain Muir](https://arxiv.org/html/2611.08376v1) uses asymmetric erase and write gates. [The scan](laland/muir.py) solves a chunk-local triangular system for the rank-one residuals with FP32 log decays and state matrices. The scalar-token path provides a reference for testing both outputs and gradients. The chunk size is 256. The implementation uses native PyTorch operations and activation checkpointing.

[History](laland/memory.py) pools one summary per 16 committed tokens. When 40 records accumulate, the oldest eight become a page with four pairs of compressed keys and value codes. Up to eight of 8,192 pages join the 32–39 recent summaries after warmup. The router breaks ties by recency. Only compressed records and vocabulary outputs use softmax. The runbook's 32.88 MiB per stream is a logical BF16 cache budget. Working tensors, allocator overhead, gradients, model weights and host-side bookkeeping are extra.

[Generation](laland/model.py) forms a normalized 256 × 32 dictionary once per block. The regularized triangular solve gives a stopped projection basis for the clean teacher targets and the reverse read map. Only the 16 × 32 predictive coordinates receive noise. The four DDIM evaluations reuse the dictionary and reset their temporary states. The decoder predicts all 16 positions in one pass. Generation commits exactly the returned tokens, including a terminal EOS if emitted.

## Prepare Nex-N3

The [Nex-N3 dataset card](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData) describes access requirements and upstream terms. Use an approved Hugging Face login. The default revision is `752b566eeaf60d94b133d604c6619d28f1e7cb1d`. The loader excludes repository metadata. Inspect actual payloads before committing to a large build.

```sh
python -m laland.data --inspect --limit 10000 --out runs/inspection
python -m laland.data --local /path/to/nex/data --out runs/n3 \
  --exclude /path/to/evaluation-texts.txt
python -m laland.schedule --inventory runs/n3/inventory.csv --out runs/planned
```

The inspection emits column, type, role, script and quarantine counts per configuration. Local input accepts `<config>/*.parquet` or `<config>.jsonl` exports. Set `--revision` to the actual export commit. Omitting `--local` fetches the pinned Hub shards. `--limit` bounds raw records per source. Each touched Hub shard is downloaded in full. Plan storage for cached shards, SQLite staging, indices, token arrays, and checkpoints. The default unrestricted build visits the entire release's eleven content configurations.

- Web and math accept `text` or `content`. QA accepts native `messages`, explicit question/answer or prompt/response fields, or completely delimited ChatML. User, system, tool and control positions are masked. Reasoning and answers are supervised. Unrecognized boundaries are quarantined. Check `schema.json` and adapt [the serializers](laland/data.py) to any unseen gated fields.
- Provide held-out evaluation texts and question stems one per line for exclusion. Normalized hashes, URL or question/problem family IDs and a shingle similarity filter remove duplicates before the deterministic 99.8/0.1/0.1 split. Near-copy detection is heuristic. Review cross-source matches and exclusions on the actual sample.
- Byte-level BPE fits a stratified train-only sample targeting 2 GiB. The store contains uint16 IDs, bit-packed masks, family and source provenance, token counts, length profiles, a tokenizer digest and file checksums. Keep the staged raw data and outputs private. Use `--verify-data` when training to rehash the entire store.
- [Packing](laland/packing.py) samples without replacement by remaining source debt. Independent examples start fresh streams. Fragments can split natural text at token boundaries to fill a window. Oversized QA waits for longer windows. Linked streams carry state through support, distractors and delayed questions. The four constructors target 40% cloze, 25% related passages, 20% delayed math and 15% changed values by linked position count. They use text overlap and boundary heuristics, with a same-budget span fallback. Review realized task counts and evidence spans before scaling. Semantic validity and usable source volumes require a corpus pilot.
- All serialized positions count, including controls, masked prompts and repeated spans. Each stage checks source totals within 0.1% while enforcing the exact input budget. A whole-response fit or inventory shortfall can stop packing. The online ledger records each example's source intervals and answer-to-evidence offsets separately from the model input.

## Train and resume

`python -m laland.schedule --out runs/planned` emits the exact source quotas, window totals and update CSV. `--cap` accepts 65536, 131072, 524288 or 1048576. The planned schedule contains 3,256,877,056 linked positions and 244 million-token streams.

| Stage | Steps, inclusive | Main behavior |
|---|---|---|
| A | 1–36,000 | Causal CE at 4K, freeze foundation teacher, fit PCA and RMS scale |
| B | 36,001–42,000 | First 500 updates freeze the backbone and reuse clean reads, then use the separate teacher through layer 27 |
| C | 42,001–45,000 | Delayed evidence and competing keys through 64K |
| D | 45,001–45,500 | Gated extension to 512K with shorter replay |
| E | 45,501–45,805 | Gated 1M adaptation with shorter replay |

The 191,395,720-parameter `pilot` retains the main schedule and vocabulary. Use `--until` for a bounded pilot. The full recipe below is intended for a provisioned training environment.

```sh
python -m laland.train --data runs/n3 --out runs/pilot --size pilot --until 2
torchrun --standalone --nproc-per-node=8 -m laland.train \
  --data runs/n3 --out runs/full --size 1b --until 45000
```

The trainer uses two AdamW learning-rate groups, warmup and cosine decay, global norm clipping, FP32 master weights and BF16 autocast on CUDA. CPU defaults to FP32 and accepts `--bf16`. Examples are split across data-parallel workers. Loss sums share global active counts before gradient reduction. Long examples carry detached state every 16,384 positions, shortening a segment when necessary to preserve a paired block. Remote positives and a hard negative can replay their source page for gradients. The implementation has no context-parallel or fused accelerator kernel. At 1M only two independent streams can be active per update. Profile memory and throughput on the target hardware before issuing a large run.

[The joint objective](laland/objective.py) adds causal CE, paired block CE, 0.1 times velocity MSE and 0.1 times routing NLL. The frozen part of B omits causal CE. Auxiliary strides are 4/8/16/16 in B/C/D/E and delayed-answer starts are always eligible. Decoder training draws 50% projected teacher, 40% detached paired low-noise estimates and 10% missing plans. Inference starts from noise.

Snapshots are atomic at complete updates and include optimizer, step, model, frozen teacher, bases, scale, corpus identity, sampler cursors, pending records and source counters. Randomness is seeded by global step and rank. Use the same world size and precision for reproducible restarts. `--resume` accepts a step file. `train.jsonl`, `ledger/` and `realized.csv` hold metrics and accounting. Reconcile completed runs with `python -m laland.schedule --realized runs/full/realized.csv --out runs/reconciled`.

## Evaluate and gate context extension

```sh
python -m laland.evaluate --data runs/n3 --checkpoint runs/full/step-45000.pt \
  --reference runs/full/step-42000.pt --length 131072 --out runs/full/gate-131072.json
python -m laland.train --data runs/n3 --out runs/full --resume runs/full/step-45000.pt --until 45500
python -m laland.evaluate --data runs/n3 --checkpoint runs/full/step-45500.pt \
  --reference runs/full/step-42000.pt --length 524288 --million-dry-run \
  --out runs/full/gate-524288.json
python -m laland.train --data runs/n3 --out runs/full --resume runs/full/step-45500.pt
```

The extension checks require finite state, at least 70% single-evidence page recall, a ten-point accuracy drop when evidence is removed, and at most 2% relative short NLL regression per language versus B. The second check also tests capacity at 1M. On failure resume C with `--cap 65536` for both remaining stages, or resume D with `--cap 524288` to replace 1M updates by 128K. Keep the cap consistent across subsequent resumes.

Use `--split test` for final held-out results. Sweep `--length` over 4096 through 1048576, `--keys` for evidence load, and `--steps` over 1, 2, 4 and 8. The evaluation reports per-language causal NLL, paired and sampled diagnostics, exact copy accuracy across ten depths, support coverage, removal, recent-only, donor-swap and oracle controls. Diagnostics use one paired example per language. The timing probe includes prefill in TTFT and commits in throughput, reporting batch 1 and 8 by default. Repeat measurements before making performance claims.

`--cases path.jsonl` accepts local benchmark exports with a `suite` field. [Adapters](laland/benchmarks.py) cover HellaSwag, ARC, MMLU, C-Eval, GSM8K, MATH, CMATH, RULER, BABILong and NoLiMa. Normalized examples can use these forms.

```jsonl
{"suite":"choice","prompt":"Which is larger?","choices":[" two"," five"],"answer":1}
{"suite":"copy","prompt":"Repeat the word lake.","answer":["lake"],"max_tokens":8}
```

Choices use length-normalized block log scores with a shared first sampled plan. Generation supports exact match, all-target coverage, last-number extraction and boxed-string comparison. These local metrics do not establish official leaderboard results or symbolic equivalence.

For controlled comparisons train separate output directories with `--variant baseline`, `sparse`, `iterative`, `mlp`, `no_history` or `full`. The deterministic iterative control shares the full model's architecture and uses four zero-initialized residual refinement calls by default. Use a common context cap for comparisons, especially controls without historical retrieval. Report actual compute and repeat across seeds before attributing differences to diffusion.
