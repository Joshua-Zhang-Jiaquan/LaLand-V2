# Streamed training audit

The checks use the frozen model paths in `31207dc`. Inputs are synthetic. No checkpoint, benchmark, training row, scheduler or CUDA device is required.

## Findings

**Dense trace blocker on the audited PyTorch build.** On CPU PyTorch `2.8.0a0+5228986c39.nv25.06`, constructing `causal_lower_right(32, 64)` under the actual training operation counter raises a `CausalBias` tensor subclass exception. Uninstrumented execution works. A packed square 16K screen misses this condition. With default cuts the dense control first traces a rectangular append on update 8,836, the second 65,536-position update. A short window can encounter the same branch if its first two cuts together fit the window. The default 1,024-token window and 4,096-token cuts avoid it.

The isolated [diagnostic](dense_bias.py) disables the Python dispatch modes only during construction of the lazy bias. It restores them before the SDPA call. The tiny CPU reference checks forward and backward matrix counts, outputs and gradients. No live implementation is altered. Recheck on the target software build and verify the fused CUDA kernel before running large dense shapes. A fallback that materializes a 4,096 by 524,288 mask would itself need 2 GiB for one byte per element.

**Bounded retrieval can still have quadratic training traffic.** `Pages.fetch` reads the same requested IDs from each physical chunk and masks out entries owned by other chunks. At backward, each indexed source in the frozen implementation receives a dense zero allocation and an indexed write. Measurements on tiny models reproduce both output sizes for the shared research K/V bank and every layer of the sparse controls. Empty page requests encoded as negative IDs still contribute. If `S` equal cuts cover `N` positions, the cumulative zeroed K/V payload is one full bank times `(S+1)/2`. The payload includes no scatter outputs, additions, router, activations or allocator padding. These are logical tensor bytes, distinct from peak allocation and actual HBM transactions.

| 200M row | Cuts | Coarse dot products | Sparse-control K/V at checkpoint boundaries | Sparse-control K/V gradient zeroes |
|---:|---:|---:|---:|---:|
| 16,384 packed | 1 | 65,536 | 0 GiB | 0.219 GiB |
| 15,936 adjustment | 4 | 38,712 | 0.219 GiB | 0.541 GiB |
| 65,536 | 16 | 557,056 | 1.75 GiB | 7.438 GiB |
| 131,072 | 32 | 2,162,688 | 0.875 GiB | 28.875 GiB |
| 262,144 | 64 | 8,519,680 | 3.5 GiB | 113.75 GiB |
| 524,288 | 128 | 33,816,576 | 10.5 GiB | 451.5 GiB |

Each long update contains 16 rows across eight ranks. The shared bank at 524,288 is 0.25 GiB at 200M and 0.5 GiB at 1B. Its gradient zeroes amount to 16.125 and 32.25 GiB per row. The per-layer sparse controls use 28 or 36 banks. Their 1B boundary K/V payload alone is 27 GiB and gradient zeroes reach 1,161 GiB per row.

**Costs vary by path.** The shape calculator enumerates the default cuts and binary archive merges. Boundary retention counts distinct K/V payload spanning checkpoint boundaries before backward, excluding the current activation graph, replay peak, Adam state, the teacher and workspace. Grouping first takes effect above 65,536, explaining the nonmonotone boundary count. The default policy retains 16 cuts per group and checkpoints each cut, layer and vocabulary loss. The 15,936 adjustment has four cuts and no independent timed profile.

* Exhaustive lookup performs a coarse scan over every preceding region, including a masked tail, and joins prefix chunks. It scales quadratically in positions at fixed cut size.
* Lexical lookup sorts 31 events per page, probes at most 62 candidates per block and copies a 6 MiB integer index per cut. The last valid page is 32,767. Angular indexing also bounds probes per block. Binary merges and chunk-wise fetches add length-dependent overhead, even when the number of selected pages stays fixed.
* Local and persistent state refinement add fixed work per block and round. Latent diffusion training also computes frozen clean targets. AR shifts the block and masks later keys. Masked diffusion allows observed slots within a block during training. Strict-prefix scoring reveals only earlier slots.
* A full dense 200M control at 524,288 requires about 9.85 PFLOP per row for forward attention products alone, counting the visible causal triangle. A tiled 1,024-token window uses about 43.26 TFLOP for those products. A fixed-width recurrent control keeps a constant-size inference state. Sparse and hybrid controls still store historical keys and values for every layer.

## Verification

From the repository root run the following commands.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m long_audit.shape
python -m long_audit.dense_bias
python -m pytest -q experiments/icml2027/long_audit/tests/test_long_path.py
```

The tests exercise 18 miniature cuts, including 17 with no CE targets, an outer group of 16, absolute evidence labels, detached latent targets, exact checkpoint replay gradients, prefix commits across uneven cuts, and same-token or future mutations. They cover five research variants and the five supplied causal controls. The lexical address check uses a zero-stride repeated page and a single synthetic final block. No full long sequence is trained or scored. The tests establish local implementation properties. Full GPU memory, runtime, cross-node reproducibility, retrieval accuracy and useful long-context behavior remain unverified.

See the [sparse backward experiment](SPARSE_BACKWARD.md) for two isolated approaches to reducing archive gradient allocation.
