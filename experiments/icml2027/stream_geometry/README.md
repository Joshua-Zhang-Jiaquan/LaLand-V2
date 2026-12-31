# Geometry of a streamed lexical AR row

**Keep the current 65K grouping for the baseline.** Its 16 segments already fit in one replay group. For an isolated efficiency trial, test one BF16 vocabulary cast per row before changing segment length. At 131K, a useful separate control is bypassing only the outer checkpoint while keeping every original group sum.

This is a standard-library shape calculator. It loads no worker, release, model, data, checkpoint or training log. All lengths, including 524,288, are arithmetic inputs only. No elapsed time, device peak, accuracy or training admission follows from the counts.

## Reproduce

From the repository root, use one CPU thread and Python 3.11 or later.

```bash
cd experiments/icml2027
python -BS -m stream_geometry.audit
python -BS -m stream_geometry.audit --compare
python -BS -m stream_geometry.audit --width 131072 --segment 4096 --group 16 --tile 256 --size 200m
python -BS -m unittest discover -s stream_geometry/tests -v
```

The grid covers 65,536 to 524,288 positions, 2,048 to 16,384 positions per segment and 256 or 512 CE targets per tile. A single case also accepts a 1,024-target tile, arbitrary positive segment counts per group and the 1B dimensions. The 200M shape uses embedding width 256 and total K/V width 128. The 1B example uses 512 and 256. Both have head dimension 64 and 248,070 active output IDs.

## Why the 16K and 65K runs can have different memory peaks

[Training](../training/train.py) packs a 32-row global batch on eight ranks when the row fits within 16K and a packed policy exists. The packed path can retain layers and CE graphs. The 15,936-position alignment update is an exception. At the [long widths](../../hl-block200/data.py) there are 16 global rows, two per rank, each with a separate forward and backward. The first stays in DDP `no_sync()`. The 65K global update therefore has twice as many positions as a regular 16K update, yet uses just one stream row at a time with nested activation recomputation. A single low memory sample cannot establish available headroom for a different execution policy.

The [research forward](../architecture/network.py) nests a checkpoint around each segment and each layer and CE tile in the normal stream. A further checkpoint wraps each group only when `width > segment * group`. At a fixed segment length, grouping changes which prefixes are retained, the additions of per-segment statistics, and potentially recomputation. It leaves the original forward archive cuts, lookup count, sort sizes and CE tiles unchanged.

## Segment boundaries and replay

The following table assumes 200M, 4,096-token segments, groups of 16, a 256-target CE tile and the native lexical archive. Boundary values sum logical BF16 K/V and 6 MiB posting snapshots saved at the end of forward. Shared chunk intervals count once. Raw IDs, recurrent carries, encoder caches, working tensors and allocator overhead are excluded from these two columns.

| Positions | Cuts | Groups | Bypass visits | Omit last visits | Full outer visits | Current boundary MiB | Bypass boundary MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | 16 | 1 | 32 | 32 | 32 | 154 | 154 |
| 131,072 | 32 | 2 | 64 | 94 | 96 | 38 | 346 |
| 262,144 | 64 | 4 | 128 | 188 | 192 | 146 | 762 |
| 524,288 | 128 | 8 | 256 | 376 | 384 | 426 | 1,658 |

Each scenario assumes one original segment visit and one backward segment replay per cut. The [outer replay hypothesis](../group_replay/DESIGN.md) adds all but the last visit in each checkpointed group. The full scenario adds every grouped segment. Bypass removes the outer checkpoint alone. These are comparison scenarios. A non-reentrant checkpoint can stop partway through a visit. Actual CUDA kernels, backward operations and bytes transferred require a trace. The counter charges each listed visit for lexical lookup. The separate CE scenarios also charge one inner CE replay per nonempty forward tile.

At 65K, changing group 16 to 8 activates the outer checkpoint. The two replay scenarios produce 46 and 48 visits in place of 32. Group sizes above 16 have no further effect at this width. At 131K, preserving 16-way sums while bypassing the outer checkpoint would retain about 308 MiB more logical forward boundary K/V and postings. Setting the group to 32 changes the reduction tree. The included FP32 example demonstrates rounding even with nonnegative terms.

### Segment and CE sensitivity at 65K

| Segment | Group | Tile | Cuts | Posting writes MiB | Lexical gathers MiB | Dense K/V zero proxy MiB | Ordinary forward CE calls |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 16 | 256 | 32 | 192 | 19.93 | 528 | 256 |
| 4,096 | 16 | 256 | 16 | 96 | 16.24 | 272 | 256 |
| 8,192 | 16 | 256 | 8 | 48 | 12.80 | 144 | 256 |
| 16,384 | 16 | 256 | 4 | 24 | 9.84 | 80 | 256 |
| 4,096 | 16 | 512 | 16 | 96 | 16.24 | 272 | 128 |

- Doubling segment length halves the number of sorted batches and index snapshots. Total new events stay at 31 per page, the per-sort input doubles, and arithmetic over token positions remains. [Binary archive merges](../architecture/archive.py) change chunk counts. Raw lookup gathers count the query page and 62 candidate rows per touched chunk. The dense zero proxy is one gradient payload at every successive prefix length, following the [archive audit](../long_audit/shape.py). Neither proxy measures actual memory traffic.
- Larger segments also enlarge the active scan, alignment features, lexical equality tensor and model activations. For example, one FP32 additive scan is about 16.3 MiB at 4,096 and 32.6 MiB at 8,192 for 200M. Optional address gates are counted only as comparisons on positive-cutoff blocks. This describes their work if enabled, with no assumption about match frequency.
- A single FP32 logit tile is 242.3 MiB at 256 targets and 484.5 MiB at 512. If all ordinary segment tiles stay live, one FP32 logit copy would occupy 3.79 GiB at 4,096 positions or 7.57 GiB at 8,192, independently of the tile size. Additional BF16 values, gradients, softmax tensors and workspaces can coexist. The named tensor sizes cannot be summed into a peak estimate.

## Proposed order of independent hardware controls

1. Preserve the active reader, lexical policy, alignment, hierarchy, residual rounds, 4,096/16 segmentation, 256-target tiles and single-row scheduling. Adapt the existing [one-row cast](../stream_cast/candidate.py) and [update harness](../stream_update/README.md) to that exact implementation. A 200M ordinary AR row at 65K has 256 nonempty projections. A detached 121.13 MiB BF16 payload reused across the row and its backward could avoid 90.49 GiB of logical forward conversion volume. This counts four bytes read and two written per weight per avoided conversion, excluding replay. Backward FP32 accumulation still needs a fresh gradient edge for each tile. Release the cache at row exit, including errors. Never reuse it across optimizer mutations or share a differentiable BF16 weight slice across tiles.
2. Compare CE tile 512 separately with tile 256. A larger tile changes GEMM geometry and the order of upstream weight-gradient accumulation. Evaluate the ordinary and linked paths independently. The illustrative sparse row here places sixteen four-token spans in the final 2K. At default 65K it has one nonempty CE projection and fifteen calls with empty tensors. The conversion estimate excludes those empty calls. Real labels and dispatch behavior vary.
3. Evaluate 8,192-token cuts only as a new shape. Check absolute page and query indices, the last 255 local writer tokens, K/V merges and gradients, FP32 scan order across cuts, clean-prefix isolation, teacher and evidence offsets where applicable, and unchanged target counts. At 131K first isolate outer replay removal at fixed 4,096/16. Keep memory-dependent checkpoint decisions outside replay. The separate [segment policy](../long_training/policy.py) also changes inner layer and CE retention and constructs a generic research model. Substitution would need explicit reader compatibility checks.
4. Keep row packing separate. The [global loss](../training/objective.py) uses ordinary positions, the global count of answer tokens and row-based auxiliary denominators. Preserve row identities, seed derivation, rank assignments, ordering, both microbatch contributions, one gradient synchronization, clipping after accumulation, optimizer state and the LR cursor. Combining the two rows can fuse uneven CE tails and change reduction order. The packed four-row policy is unavailable at these widths. Row-scoped cast and rank reuse also assume one row.

The [cycle-four recipe](../cycle_four/campaign.py) binds its registered configuration and source identity. Even the broader generic [65K stream](../long_training/policy.py) and [later-stage stream](../staged_training/contract.py) limit segment lengths to 2,048 or 4,096 and groups to 1–16. The flags in this calculator describe shape compatibility only. Any alternative needs separate review, identical saved inputs and an independent restart. Compare route IDs, sufficient statistics, gradients, clipping, weights, Adam moments and replay across all ranks. Measure maximum-rank synchronized time, peak allocated and reserved memory after warmup, and the existing numerical and development gates before adoption.
