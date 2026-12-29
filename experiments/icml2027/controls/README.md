# Standard single-pass controls

These models share the historical vocabulary, tied factorized input and output weights, pre-norm residual stack, rotary query and key scaling, SwiGLU feed-forward layers and causal language objective. None uses an auxiliary teacher, a router loss, an H/L split or iterative refinement. The [research model](../architecture/README.md) remains a separate comparison. These controls compare attention mechanisms at matched parameter count. Training and generation work still differ.

## Release and interface

Use a separate source snapshot that pins the controls package, architecture dependencies including the vocabulary cache at 52c103e, the historical model, the paired trainer and evaluation adapter. Keep the prior release and checkpoint identities intact. Register a distinct trainer model family `controls` and save the complete config and source digest in each checkpoint. An example architecture payload is `{"size":"200m","family":"window","decoder":"ar","window":1024,"tile":128}`.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q experiments/icml2027/controls/tests
```

```python
import controls

cfg = controls.preset(size="200m", family="hybrid")
net = controls.build_model(cfg)
rows = controls.corruption(ids, answers, seed=42)
ce, route, mass, aux = net(ids, *rows, policy=(8, 1024, 60))
```

Keep the same paired seed, row order, plain and linked denominators, vocabulary and answer weights as the matched research run. CE is the unnormalized sum per row. The route and auxiliary vectors are zero. The optional policy specifies retained layers, CE chunk width and GiB threshold for holding CE logits. The example is unqualified on hardware. Stream longer rows with `segment` and `group`. Use the separate causal development adapter. Sparse controls have no native 128-token region search. Report the coverage of regions induced by the fine shortlist separately.

For a clean segment, `hidden, state = net.hidden_causal(ids, state)` produces hidden slot j for the target at slot j. The first prediction uses the saved prior hidden or the reserved boundary embedding. All following predictions use the preceding token's causal output. Apply `net.logits(hidden[:, suffix])` only on needed slots. Each cache position corresponds to an actual clean input token. `commit` accepts arbitrary clean lengths. `predict(state, prefix=x, return_state=True)` returns first-unknown logits, a completed 32-token block containing the clamped prefix, selected pages for those first logits, a background statistic and the new state. A cached first-logit read is already determined. Apply forced pages during the original prefix append.

## Parameter match

| Preset | Shared stack | Dense, window, linear or sparse | Hybrid | Pilot target |
|---|---|---:|---:|---:|
| 200m | 28 layers, width 640, FFN 2,016, 10 query and 2 KV heads | 199,675,520 | 199,693,440 | 199,635,840 |
| 1b | 36 layers, width 1,536, FFN 4,128, 24 query and 4 KV heads | 1,011,004,928 | 1,011,060,224 | 1,011,708,416 |

All counts are within 0.08% of their respective targets. The extra hybrid parameters calibrate the linear partition per head. The lexical index has no trainable projection.

## Attention and cost

- **Dense** uses causal grouped-query scaled dot-product attention. Cached multi-token appends use lower-right alignment. Square requests use native causality without a materialized mask. Large CUDA products require fused SDPA. Verify backend availability on the actual image. Total attention work is quadratic and per-layer K/V storage is linear. The functional incremental cache concatenates the growing prefix, adding copy traffic.
- **Window** computes exact rolling attention over the current position and at most 1,023 previous keys by default. Each tile of 128 queries sees up to 1,151 keys with its own band mask. Arithmetic is linear in sequence length for fixed window and tile. Each layer retains the last 1,023 keys and values. The masked SDPA fallback may materialize multiple temporary score matrices during training. Start with low layer retention and profile separately.
- **Linear** computes inclusive normalized positive-feature attention. A 32-slot triangular product handles the current block. Exclusive FP32 states summarize preceding blocks with one fixed matrix per KV head. There is no exact historical K/V archive.
- **Sparse** ranks historical page means in tied embedding space. The previous completed page queries the four-table index, excluding itself. It supplies the latest page plus two earlier candidates to every layer. The selected IDs are shared across layers and cached across an open block. Each layer computes softmax over its own exact history and causal local keys.
- **Hybrid** uses the same selection and exact partition. It restores a count-adjusted additive linear background excluding the exact historical pages. The most recent page is set aside and the other selected contributions are subtracted once per layer.

The sparse and hybrid baselines retain per-layer K/V for the full archive. At 524,288 tokens the logical BF16 payload per stream is 7 GiB at 200M and 18 GiB at 1B, before index, activations, temporary copies and allocator overhead. Both use bounded candidate probes. Their functional archive merges and lookups still have length-dependent overhead. Apply the same measured cost and development gates before long-context promotion.

## Application-level instrumentation

Use `from controls.meter import instrument` then `wrapped = instrument(net.eval(), counters)` with an empty dictionary. Run the same requests in a **separate replay** after normal latency measurement. The wrapper supports these controls, the original block pilot and the research architecture. It adds no persistent hooks. Reductions for counters may synchronize devices.

- `committed_tokens` and `inserted_pages` count ingested clean tokens and completed 16-token pages across rows. A read-only prediction probe never inserts a dummy block.
- `index_queries`, `index_candidates` and `selected_pages` count logical block selections, valid returned candidates and selected older pages. `candidate_misses` counts nonempty searchable prefixes with no valid candidates after fallback. These are independent of any evidence labels.
- `cache_hits` and `cache_misses` count logical exact K/V page requests served on the model device and staged remotely. They include per-layer reads for the standard sparse controls. `staged_pages` counts valid remote pages. `h2d_bytes` and `d2h_bytes` account for archive payloads and request IDs including padded slots. They exclude model weights, loading, allocator traffic and synchronization overhead.
- `state_host_bytes` and `state_device_bytes` are high-water marks of resident tensor storage observed after model calls, deduplicated across views. The corresponding `kv`, `archive` and `index` categories overlap with the total. CPU tensors count as host storage. `index_occupied` and `index_capacity` measure valid and allocated integer ID slots. Unsupported counters may be absent.

The synthetic CPU tests compare all five attentions against explicit references, validate streamed gradients, causal prefixes, partial caches, generation and instrumentation. They provide no H100 performance estimate or evidence of retrieval quality.

## Current launch restriction

The initial dense implementation retains concatenated KV prefixes under nested activation checkpointing. A CPU storage-lifetime check found that all intermediate prefixes survived until backward. At 4,096-token segments, the BF16 dense 200M model could retain 110.25 GiB of KV alone at 262,144 positions and 444.5 GiB at 524,288. Keep that dense path off the long-context schedule until the cache implementation and lifetime tests are updated and actual hardware memory is qualified. The separate 16K pilot and the original objective arms do not use this dense controller.
With the optional research copy head enabled, `copy_candidates` counts valid token positions in prepared pointer reads. `copy_id_host_bytes` and `copy_id_device_bytes` are separate high-water marks already included in the archive and total carry. Archive transfer counters include the additional two ID requests and token payload when offloaded.
