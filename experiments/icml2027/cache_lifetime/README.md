# K/V storage during native control inference

At 200M, batch eight and 524,288 positions, a final **56 GiB** BF16 cache requires **at least 111.5625 GiB** during native full prefill for dense, sparse and hybrid controls. This alone exceeds the 80 GiB reference in [transfer readiness](../transfer_readiness/capacity.py). The mandatory [serving grid](../evaluation/SERVING.md) includes this pass even if the shorter prompt and generation fit. At 1B the final batch-eight cache alone reaches **144 GiB**.

These are integer lower bounds for one-device eager inference with compact, resident BF16 keys and values and the current CPython state references. No tensors, cases or checkpoints are used. Exclusions include weights, temporary tensors within layers, allocator overhead, attention workspaces, archive metadata, index, routing and hybrid recurrent state. A bound below 80 GiB leaves feasibility open. The control analysis excludes the research model's shared archive and the separate window and linear families.

## Why states overlap

For span `N`, multiply each position below by `C = 2 × 2 × layers × KV_heads × 64 × batch` bytes. The [presets](../controls/config.py) use 28 layers and two K/V heads at 200M, 36 and four at 1B. [Control.hidden_causal](../controls/network.py) holds the incoming state while building a new tuple for all layers. The [meter](../controls/meter.py) counts each returned state separately. The [integer trace](account.py) unions live chunks by their half-open position ranges at each return. Every new chunk ends at a strictly increasing offset, so equal ranges across versions share storage. Overlapping unequal ranges count separately.

* **Full prefill.** [Serving](../evaluation/serving.py) commits all N positions in pieces of 4,096. [Dense inference](../controls/attention.py) concatenates the previous and incoming K/V. [Sparse and hybrid](../controls/sparse.py) feed completed blocks into [Pages.append](../architecture/archive.py), merging while the old chunk's page-count bit length is at most the incoming one. Each grid length has a power-of-two piece count. The last append coalesces every previous chunk. All three families therefore retain `(N − 4096) + N` positions simultaneously.
* **Served request.** The full prefill state is deleted. [Inference](../evaluation/inference.py) commits N − 256 fresh prompt positions, then generates eight 32-token blocks. Each control commits all 256 individual tokens including the last. Dense keeps four distinct versions at the final token. The original prompt in `_serving_call`, block entry in `generate`, previous token and new state need `(N − 256) + (N − 32) + (N − 1) + N = 4N − 289` positions. Even omitting the prompt reference gives `3N − 33`, nearly 84 GiB at 200M, batch eight and 262,144.
* **Shared pages during generation.** The final prompt piece has 3,840 positions or 240 pages. It stays separate from the preceding 256-page chunk. Generated blocks coalesce to only 16 pages. The prompt is shared throughout. At the final append, 224 generated positions plus a 31-token partial block coexist with the new 256-token chunk. The union is `N + 255`.

## Lower bounds in GiB

Each entry gives batch 1 / batch 8, rounded to three decimals. Full prefill and served request peaks are separate. The final and full prefill columns apply to all three families.

| Span | Size | Final | Full prefill | Served dense | Served sparse or hybrid |
|---:|---|---:|---:|---:|---:|
| 16384 | 200M | 0.219 / 1.750 | 0.383 / 3.062 | 0.871 / 6.969 | 0.222 / 1.777 |
| 16384 | 1B | 0.562 / 4.500 | 0.984 / 7.875 | 2.240 / 17.921 | 0.571 / 4.570 |
| 65536 | 200M | 0.875 / 7.000 | 1.695 / 13.562 | 3.496 / 27.969 | 0.878 / 7.027 |
| 65536 | 1B | 2.250 / 18.000 | 4.359 / 34.875 | 8.990 / 71.921 | 2.259 / 18.070 |
| 131072 | 200M | 1.750 / 14.000 | 3.445 / 27.562 | 6.996 / 55.969 | 1.753 / 14.027 |
| 131072 | 1B | 4.500 / 36.000 | 8.859 / 70.875 | 17.990 / 143.921 | 4.509 / 36.070 |
| 262144 | 200M | 3.500 / 28.000 | 6.945 / 55.562 | 13.996 / 111.969 | 3.503 / 28.027 |
| 262144 | 1B | 9.000 / 72.000 | 17.859 / 142.875 | 35.990 / 287.921 | 9.009 / 72.070 |
| 524288 | 200M | 7.000 / 56.000 | 13.945 / 111.562 | 27.996 / 223.969 | 7.003 / 56.027 |
| 524288 | 1B | 18.000 / 144.000 | 35.859 / 286.875 | 71.990 / 575.921 | 18.009 / 144.070 |

## Allocation and copies

The CSV counts cumulative logical destination bytes of explicit cache concatenations and clones, including intermediate merges. This is a copy floor. Count an output once, without adding input reads. The allocation floor also includes fresh cache payload, the first rotated dense K or both streams entering each aligned sparse prefill append. Decode's completed page is already charged to its partial concatenation. Padding and layout conversions may add copies. These sums can exceed simultaneous residency by orders of magnitude. They cannot establish actual allocator traffic, HBM bandwidth or speed.

| 200M, batch 8, 524,288 | Copied GiB | Allocated GiB |
|---|---:|---:|
| Dense full | 3,611.781 | 3,612.000 |
| Dense served, including prompt | 17,944.268 | 17,944.486 |
| Sparse or hybrid full | 392.000 | 448.000 |
| Sparse or hybrid served, including prompt | 281.831 | 337.804 |
| Sparse or hybrid full with proposed split | 280.875 | 336.875 |

For `q = N / 4096`, dense full copy work is `C × (4096 q(q+1)/2 − 2048)` because only V is cloned on the first append. The shorter prompt saves `256 C`, then decode adds `C × (256N − 32640)`. Sparse full merges write `C N log₂(q)`. The shorter prompt omits the final merge chain of `C × (2N − 8192)`. Decode adds `C × (8 × (527 + 496) + 768)` for partial concatenations, partial clones and whole-block merges. With the default warmup, five repeats and one separate metered replay, sum six full and seven served passes for work. Take the maximum for simultaneous state bounds.

## Possible mitigation

Splitting only the final full-prefill piece into 3,840 then 256 keeps the sparse or hybrid state union at `N C`. Every block-aligned second piece below 2,048 avoids coalescence. An equal split cascades again. For dense the proposed split worsens the full overlap to `(2N − 256) C`. Dense may benefit from a request-owned, preallocated append buffer with immutable visible prefix lengths and safe handling of branching readers. No lifetime change alone can fit the 144 GiB final payload on one 80 GiB device. A different placement or representation requires separate cost and numerical validation.

The split is a counterfactual using all N input positions. Changing chunk shapes can affect numerical results or routing. Any implementation needs separate parity checks, a versioned matched timing protocol and actual peak measurements. This study changes no serving or training path.

Run from the repository root. CSV rows named `sparse` cover both sparse and hybrid. `prompt` is a component of `served`. `split` denotes the hypothetical full prefill.

```bash
python -I -B -S experiments/icml2027/cache_lifetime/account.py
python -I -B -S -m unittest discover -s experiments/icml2027/cache_lifetime/tests -t experiments/icml2027 -v
```
