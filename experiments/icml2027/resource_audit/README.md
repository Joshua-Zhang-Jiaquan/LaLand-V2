# What scales with context in the frozen H/L implementation?

The [receipt](receipt.json) separates observed tiny CPU operations from shape projections at 16,384 through 524,288 tokens. All inputs are synthetic. No checkpoint, real examples or accelerator timings enter these numbers. Use the results to identify work worth measuring on hardware. They establish neither an end-to-end speed advantage nor long-context accuracy.

## First result

A fixed two-page historical selection bounds the size of the corrected attention bank. Three additional costs survive that bound.

* Every functional archive fetch gathers every physical chunk, including padded lanes. Binary merging gives logarithmic chunk count and cumulative concatenation work of order N log N at fixed cuts. The original dense gather derivative can create quadratic cumulative zero payload.
* The lexical index holds 6 MiB per row. Each immutable update creates another full-size snapshot. The exhaustive variant repeatedly pools the prefix and can scan quadratically in a complete decode.
* A decoder can reuse a prepared bank across reveals and still run many output projections. A 32-slot generation calls the output path five times for diffusion and 33 times for AR. The frozen serving context disables autocast caching. Repeated FP32-to-BF16 output conversions account for more logical bytes than the sparse page fetches in the cases below.

## Scope and units

The source digest covers the top-level research architecture modules, block model, inference, serving, long-context branching and the three long-probe files used in the analysis. The source revisions are **a721636** and **ebdcad0**. No change to those sources is required.

The tables use batch one, 200M dimensions, H/L split, local execution without a latent cell, gated surviving correction, lexical routing, a 64-wide pointer and the four-pass masked decoder, except where specified. These are explicit shape scenarios. No run identifier or performance measurement is attached. [The calculator](budget.py) also covers the 1B preset, AR, hierarchical or collapsed execution, persistent refinement, learned indexed and exhaustive routing, and several correction controls. It rejects eviction and host staging.

A byte count describes logical values of a named tensor or operator output. It does not measure HBM transactions, kernel time, allocator high-water marks, hardware cache behavior or process RSS. Never sum persistent sizes with cumulative outputs to estimate peak memory. One MAC is one scalar multiply-accumulate. The MAC fields name individual matrix products. Softmax, RMS, masks, reductions, parameter storage, non-attention feedforwards, optimizer state, transient workspaces and checkpoint replay require separate accounting.

## One aligned serving request

The prompt contains span minus 256 positions. The engine generates eight new blocks. These counts include prompt commits and the final clean writes. The last column covers the output of weight conversions for all counted matrix operators with FP32 source parameters, BF16 autocast and no conversion cache.

| Span | Final carry MiB | Cumulative chunk gathers MiB | Cumulative archive concatenations MiB | Index snapshots MiB | BF16 cast outputs GiB |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 17.46 | 1.13 | 5.50 | 72 | 9.15 |
| 65,536 | 47.65 | 1.63 | 86.00 | 144 | 11.36 |
| 131,072 | 87.90 | 1.88 | 247.00 | 240 | 14.31 |
| 262,144 | 168.40 | 2.13 | 649.50 | 432 | 20.21 |
| 524,288 | 329.40 | 2.38 | 1,615.50 | 816 | 32.01 |

The independent full-span prefill timed by [serving.measure](../evaluation/serving.py) is discarded before each serving request. Its work belongs in benchmark accounting separately. At defaults, one warmup and five repeats run six such prefills and six served requests. The optional meter replay adds a seventh request. These invocations must not be charged to one user request.

One 16-token archive page stores 8,192 BF16 K/V bytes, 2,048 FP64 gate-history bytes and 64 int32 token-ID bytes. At 524,288 positions, K/V alone occupies 256 MiB. Gated history adds 64 MiB and IDs add 2 MiB. The remaining carry covers the index, encoder states, shared prior and full states, final hidden vector and gate offset. The archive grows with sequence length despite a fixed-size recurrent state.

Persistent refinement changes prefill. The same final span with two persistent deterministic rounds executes 136 batched plans over 16,384 blocks, with roughly 1.78 GiB of logical chunk gathers. The local case executes eight plans over eight generated blocks with 2.38 MiB. Local clean commits skip the high-level query, lookup and correction. Persistent commits use them to form the carry. Both generation paths prepare one pair per output block and reuse the prepared proposal for its completed clean write.

## Correction and read arithmetic

Let v equal KV heads times head dimension d, D equal model width, and S equal 2v(d+1). A shared state contains S FP32 values. At 200M, S equals 16,640, or 65 KiB. A full 4,096-token commit forms a shared write matrix stack of 256 such states, or 16.25 MiB. This is a single tensor size. Other intermediates coexist.

* A clean shared write costs S MACs per position. Each encoder layer also writes S MACs per position, reads 2D(d+1) linear MACs and computes two exact products for 32 slots.
* One plan computes 32 × 2D(d+1) linear MACs per block. The surviving correction starts from a carry already excluding recency. It reconstructs the two older pages at 32S MACs per block, or 532,480 at 200M. The additive subtract-all control reconstructs 48S. Uncorrected reads skip reconstruction. Reserved padding still executes the products.
* With gated history, two per-page matrices use 2S scale multiplications, S reduction additions and S subtractions per block. Coefficients use 4v FP64 exponentials. [The calculator](budget.py) separates gate projections, FP64 logs, tiled scan lanes, divisions, products and prior transport. The first read with no history uses an additive sentinel. No numerical-stability conclusion follows from an operation count.
* Each decoder pass performs 32 × 2D(d+1) linear MACs per layer and two exact products over 80 lanes per slot, including masked AR lanes. Reconstruction is shared across layers and reveals. An AR decode performs 32 body passes with this implementation.

## Prefix work and scaling

For C equal sequential cuts, a power of two, binary concatenations of equal-sized appends emit exactly log₂ C times the final archive payload. A fetch from k extant chunks gathers all k outputs before selection. [The shape simulator](budget.py) follows actual chunk sizes even when a 4,064-token or 3,840-token final prefill cut is followed by 32-token writes. It counts raw gather outputs separately from masks, reshapes and final bank storage.

The following is a **hypothetical decode from an empty prefix**, one 32-token append at a time. Its first read uses the FP32 K/V sentinel. This workload is much longer than the fixed 256-token serving request.

| Route at 524,288 | Chunk gathers GiB | Archive concatenations GiB | Index snapshots GiB | Additional repeated prefix work |
|---|---:|---:|---:|---|
| Lexical | 3.507 | 4.402 | 96 | 62 candidates per eligible query |
| Learned indexed | 6.576 | 4.621 | 17 | 64 hash candidates per query |
| Exhaustive | 3.076 | 4.621 | 0 | 127.969 GiB pool inputs and 127.977 GiB dense route concatenations |

The exhaustive scan makes 32,512 coarse region dots at 16K and 33,546,240 at 524K. It also considers 40 fine pages per query. Lexical reranking performs 256 token comparisons and 225 adjacent-pair checks per candidate slot plus within-query deduplication. The indexed variant has fixed probes and an extra initial int32 table allocation. The snapshot column counts each persistent output table once. Bounded probe count alone cannot establish linear end-to-end work.

### Repeated prefixes in five-way evaluation

The native [branch iterator](../evaluation/long_context.py) reuses prefixes through 4,096-token boundaries A and B around the two source locations and through boundary C before the final question. For span N, the five generated arms jointly commit 5N − A − B − 2C positions. [The branch calculation](budget.py) also counts distinct state references and physical chunk identities at the first yield. A common prefix may survive in a parent and in independently merged descendants. The next table uses artificial source positions. The live-state figures are a lower bound on simultaneous application storage at that point. They omit model, input, Python, workspace and subsequent generation state.

| Synthetic source position at 524,288 | Cumulative committed positions | Distinct carries at first yield | Distinct carry payload MiB |
|---:|---:|---:|---:|
| 16 | 1,323,008 | 5 | 1,156.43 |
| 262,144 | 929,792 | 6 | 761.33 |
| 523,776 | 540,672 | 2 | 336.78 |

The regression checks use the native branch iterator at 16K with artificial zeros and a one-byte-per-page stub. No document, binding, evaluation split or stored example is needed.

## What the differentiable K/V probe covers

[long_probe/schema.py](../long_probe/schema.py) defines eight K/V cases through 65,536 tokens. Each rank returns the same number of logical output and leaf-gradient elements for all three archive methods. The independent calculator reconciles these elements against every case after multiplying by the eight logical ranks. The per-rank receipt excludes extra forward work from replay.

In the original gradient, every physical chunk gets a dense zero buffer before indexed accumulation, even when every logical ID is invalid. For two BF16 banks, batch B, v channels, earlier prefix P, cut length L and C equal cuts, the cumulative logical zero payload is

```text
4 B v [ C P + L C(C + 1) / 2 ] bytes
```

For v = 128, B = 1, L = 4096 and P = 0, the 524K extrapolation gives **16.125 GiB** of cumulative zero payload, 256 MiB final K/V input gradient and 384 MiB gathered output. This is quadratic at fixed L. The tiny CPU derivative trace independently observes a second equally sized set of functional index-put outputs. A different backend can fuse or reuse outputs. The formula applies to this original gradient path. [Sparse and grouped gradient work](../long_audit/SPARSE_BACKWARD.md) requires separate accounting.

The [qualification checks](../long_probe/checks.py) include selected corrected-state comparisons, two rectangular dense geometries and two tiny persistent prefix configurations with a boundary at most 61,440 tokens into a 65,536-token artificial sequence. They cannot establish full-model training feasibility, accuracy at 524K, or full serving cost.

## Isolated reuse experiments

1. [ProjectionCache](reuse.py) uses one immutable BF16 copy of the sliced output table and transposed reduction projection per request. The learned input embedding remains FP32. A request for 256 aligned generated positions forms 40 output projections under diffusion or 264 under AR. Both score 264 logit rows per row of the batch. A 121.44 MiB cache at 200M can eliminate **4.625 GiB** or **31.190 GiB** of logical BF16 conversion outputs respectively. The vocabulary MAC count stays unchanged. Construction requires a frozen eval-mode CPU request, inference mode, BF16 autocast with caching disabled and versioned FP32 sources. Parameter changes invalidate the cache. Concurrent changes and writes through untracked aliases are unsupported.
2. [shared_continuation_nll](reuse.py) prepares one read-only plan and bank per visited block, reveals each true token only after scoring it, and preserves the native clean commit at boundaries. The strict 256-token local example drops from 256 plans to eight and from 79,847,424 to 2,495,232 gathered bytes. Both still perform 256 body passes. Persistent scoring also prepares the native clean commit plans. Generation already shares one plan across reveals.
3. [PrivatePostings](postings.py) demonstrates an alternative for a **single serial owner** of a lexical stream, outside the model. Clone once at a branch, then offer 31 three-entry updates per page. Each block offers 744 bytes of int32 postings with 496 bytes of prior posting reads, excluding hash operations, intermediate tensors and reduction internals. Duplicate tokens and hash collisions on one page offer identical updates. Publish a full cloned snapshot at each additional fork. Replacing the immutable index inside a training replay or branch with shared mutable storage would violate prefix isolation.

Tests compare every element of generated logits, tokens, selected routes, returned state and strict losses. They cover partial prompts, independent batch seeds, changed future suffixes, gated state, persistent latent noise, AR and masked decoding. They also check version guards, index parity with duplicate and colliding keys, and capacity rejection. No production code uses any of these prototypes. Validate numerical equivalence, allocation peaks and full end-to-end request timings on the target hardware before proposing any deployment change.

## Reproduce on CPU

Run from the integrated repository root with the frozen source revisions present. The CLI refuses a changed source digest. It consumes no runtime inputs. The deterministic receipt includes source fingerprints, tiny observations, arithmetic scenarios and the long-probe workload reconciliation.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
python -m resource_audit.audit > /tmp/hl-resource-replay.json
cmp /tmp/hl-resource-replay.json experiments/icml2027/resource_audit/receipt.json
python -m pytest -q -p no:cacheprovider experiments/icml2027/resource_audit/tests
```
