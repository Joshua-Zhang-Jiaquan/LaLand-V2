# Immutable lexical snapshots for long decode

This isolated CPU prototype addresses the lexical index copy cost identified in the [resource audit](../resource_audit/README.md). The existing [sparse K/V adjoint prototypes](../long_audit/SPARSE_BACKWARD.md) and [operator probes](../long_probe/README.md) already investigate first-order gradient accumulation, repeated page IDs and checkpoint replay. Their remaining accumulation and hardware risks are separate. This experiment changes only inference index storage and leaves the original shared K/V path intact.

**Result.** Both variants preserved every ranked candidate across a synthetic 524,288-position trace. One rewrites a full table every 32 blocks. The other staggers the same work across four stripes. The latter is the more promising candidate for a latency-sensitive follow-up, given its smaller compaction spike in the paired CPU measurements. No live training or serving code imports this package.

## Mechanism and prefix isolation

The [frozen lexical selector](../architecture/lexical.py) stores the three latest distinct complete pages for each of 524,288 buckets. A complete 32-token block emits 62 unigram or adjacent-pair events. Its query uses the preceding page, whose own rank-zero entry is reserved for exact recency. The original implementation clones a 6 MiB int32 table per row on each update after initialization.

[Snapshot](index.py) retains an immutable base and sorted int64 events. One 34-bit packed value combines a bucket with a 15-bit absolute page ID. Deduplication happens within each incoming page. Different pages remain distinct even when tokens or pair hashes repeat. Padding is one integer beyond any valid packed event. Old snapshots never share writable updates with descendants.

A query locates the end of a bucket run by binary search. The last three matching buffered pages and the base triple suffice because their histories are disjoint and all buffered events for that bucket are newer. The native reranker still validates pair matches against raw token IDs. On compaction, the immediately preceding two distinct same-bucket events determine each event's offered triple. Missing predecessors come from the old table. All three ranks increase monotonically, so an integer maximum reduction gives the final triple independent of writer order. Sentinels offer three negative ones and cannot alter a valid posting. Only a fresh output buffer is populated in place during initialization.

[Striped](striped.py) stores four separate contiguous 1.5 MiB base tensors. It rewrites one every eight blocks and shares the other three with older states. Folding removes that stripe's events. At each fold, either fewer than 32 blocks have arrived or the least recently folded stripe was refreshed at most 24 blocks ago. At most 24 × 62 events can remain, irrespective of hash skew. A subsequent seven blocks bring the maximum retained overlay to 31 × 62 × 8 = 15,376 bytes per row. The next append can temporarily sort 32 × 62 events. Every lookup gathers from as many as four base tensors and searches the buffered events.

The public state operations take one defensive copy when importing a trusted dense prefix. They return independent dense exports, freshly gathered triples or new immutable snapshots. Treat the private tensor fields as read-only. A read-only query returns the same snapshot object. A write advances exactly two pages. Scoring happens before inserting either of those pages. Raw ID pages, correction coefficients, linear memory, H/L state, decoder weights and sampling seeds remain under native control.

## Exact synthetic replay

[replay.py](replay.py) checks the original and candidate alongside each other from an empty state. A deterministic CPU generator uses random IDs across the 18-bit domain, repeated tokens, equal whole pages and deliberate adjacent-pair hash collisions. The contiguous raw ID view contains only the prefix through the current block. The full-length test isolates the index. It does not run a language model over 524K tokens.

| Per stream, 16,384 blocks | Native | [Snapshot](receipt.json) | [Striped](striped_receipt.json) |
|---|---:|---:|---:|
| Cumulative new persistent snapshot outputs | 96 GiB | 3.117 GiB | 3.208 GiB |
| Full or partial table outputs | 96 GiB | 3 GiB | 3 GiB |
| Largest table output per streaming step | 6 MiB | 6 MiB | 1.5 MiB |
| Event sort lanes | 1,015,808 | 17,776,640 | 34,002,784 |
| Buffered binary searches | 0 | 492,032 | 507,873 |
| Complete table comparisons with native | — | 512 | 2,048 |
| Ranked candidate mismatches | — | 0 | 0 |

Both candidates matched all 1,015,808 ranked values, all 3,047,424 touched posting values and the final table digest. An older page more than 32 pages back was selected in 13,795 blocks. Every compaction boundary was compared to a fully materialized native index. The two receipts were produced separately on one CPU thread, with maximum process RSS below 600,000 KiB in the paired replay run.

The calculator counts every newly owned tensor's storage bytes by comparing the previous and current snapshots. It verifies the result against a shape recurrence. At a non-compacting step with k buffered blocks, a new delta has k × 496 bytes per row. At a fold, add the new table or stripe and count any retained delta. Sort outputs, searches, gathers and reduction scratch are additional work. Some sort outputs become the new delta, so the two categories overlap. These quantities cannot be summed to infer peak memory or HBM traffic. Long-lived forks may retain old tables, deltas and raw archives. The approach preserves the original fixed index bound per state and adds bounded buffering. It has no effect on the growing K/V archive.

## CPU timing and a negative result

The [microbenchmark](benchmark.py) starts from a dense eight-page prefix and times one precomputed 31-bucket lookup plus one two-page write. The time excludes prefill, conversion of the initial dense prefix, query hashing, ID archive access, exact reranking, model execution and export. It uses one CPU thread, 256 updates per repetition, one warmup, six alternating paired repetitions and checked outputs. A separate dispatch replay counts visible operator outputs that do not alias those operators' inputs. The numbers can vary with host load.

| Paired run | Native p50 / p99 µs | Candidate p50 / p99 µs | Candidate output bytes per 32 steps |
|---|---:|---:|---:|
| [Search-based compaction](cpu_search_observation.json) | 625 / 1,185 | 159 / 1,885 | 8,041,852 |
| [Direct predecessor compaction](cpu_observation.json) | 619 / 1,162 | 165 / 1,955 | 7,660,924 |
| [Staggered stripes](cpu_striped_observation.json) | 620 / 1,161 | 201 / 714 | 8,271,076 |

The native observable output was 201,969,376 bytes per 32 steps in each pair. Both full-table approaches worsened p99. Direct predecessor extraction reduced scratch while leaving the periodic 6 MiB rewrite. Staggering lowered the observed tail in its own paired run, with extra lookups and sort lanes. These are single-host CPU observations. They establish no GPU or end-to-end serving speedup.

## Integration boundary

The [adapter](adapter.py) accepts CPU inference only. For long prompts, use native packed prefill, convert once with `begin_decode(state, storage=Striped)`, use the same `storage` for single-block calls to the adapter's `lookup`, then call `end_decode(state)` if native resumption is needed. The single-table variant is the default for both entry points. Explicit multi-block commits fall back to the native parallel selector. Materializing and re-importing a dense index can dominate this fallback. The [scoped network tests](tests/test_network.py) demonstrate the handoff without a production dispatch option.

For 256 generated positions starting at a freshly converted packed prefix, eight updates write 48 MiB of native tables per row. Snapshot writes 17,856 delta bytes. Striped writes that delta payload plus one 1.5 MiB stripe. Both pay a one-time 6 MiB import and any export costs separately. This differs from the long decode-from-empty scenario above.

The tests cover AR and diffusion, local and persistent latent updates, FP32 and BF16, clean commits, partial prompts, history-free reads, changed future IDs, repeated keys, hash collisions, forks across compaction, two-row streams, export mutation, invalid inputs and the 32,768-page limit. The model checks compare complete tiny-model logits, selected and ranked IDs, generated tokens, attention mass and committed carries. The adapter has no training, offload, concurrent mutation or hardware metering support. Directly patching module globals is confined to single-process tests. A production proposal would need explicit dispatch, instrumentation, original-versus-candidate GPU parity and end-to-end measurements across stream counts and branch lengths.

## Reproduce

From the integrated project root, use the frozen lexical implementation from a721636. The deterministic commands read no checkpoints or stored panels.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -p no:cacheprovider experiments/icml2027/lexical_cow/tests
python -m lexical_cow.replay | cmp - experiments/icml2027/lexical_cow/receipt.json
python -m lexical_cow.replay --striped | cmp - experiments/icml2027/lexical_cow/striped_receipt.json
python -m lexical_cow.benchmark --search-reference
python -m lexical_cow.benchmark
python -m lexical_cow.benchmark --striped
```
