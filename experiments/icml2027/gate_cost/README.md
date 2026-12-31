# Synthetic CPU selector cost

This harness measures address selection with batch size one. Its three policies are the native cycle-four lexical ranker, the four-token suffix gate and the four-or-eight-token cued gate. All inputs are generated. It loads no weights or data files. Model computation, generation, training throughput, accelerator cost and task quality are outside this measurement.

## Reproduction

Run from the repository root on an otherwise quiet CPU. Use the same CPU affinity, Python and Torch build for compared runs. Pin the process to one available logical CPU when possible. The CLI sets both Torch thread pools to one.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m unittest discover -s experiments/icml2027/gate_cost/tests
GATE_COST_CPU_TEST=1 python -B -m unittest discover -s experiments/icml2027/gate_cost/tests -p test_benchmark.py
python -B -m gate_cost.benchmark --length 16384 --documents 8 --repeats 6 > gate-cost-16k.json
```

The first command that runs tests uses only Python and NumPy. The opt-in integration test executes the real three-way CPU harness with two generated documents. The other supported length is 65,536. At least two documents and positive multiples of six repeats are required. Each document is released before the next one is prepared.

## Workloads and verification

- `train_chunk` times one full-document selector call from an empty state. It includes the sorted-event writer, index allocation and all causal address decisions. A 16,384-token call has 512 query blocks, of which 384 have positive local cutoffs.
- `read_256` times eight successive read-only selector calls for the last eight 32-token blocks. Each call uses its own prebuilt chronological state. At 16K the visible prefixes range from 16,128 to 16,352 tokens. The harness prefills in segments of up to 4,096 tokens and commits the generated clean blocks in order. The prompt, snapshots and terminal index are constructed once per document. Their combined setup wall time is recorded separately. The eight-call timer excludes these writes.

Each document mixes high- and low-repetition regions. Eight injected cases in its final 256 positions exercise local candidates, distant matches of both lengths, fallback and the page-end continuation boundary. These are coverage controls. Their frequencies do not estimate real traffic.

Before timing, every selector must reproduce the expected final eight pairs, match its own full 62-slot rankings between streamed and packed access, and produce the same terminal index. The harness checks that native counters and extra gate counters equal the static formulas. Every timed result is checked against the untimed version outside the clock. The input and snapshot hashes must remain unchanged. `correctness_sha256` covers all ordered document proofs, including input, state and rank hashes and changed-pair counts. Clock readings are excluded. Compare this digest across repeats of the same length and document count. Separate source hashes identify the selector and harness implementations.

## Timing and intervals

Each document alternates the starting workload relative to its predecessor. Each workload gets an untimed diagnostic pass and one untimed warm-up per method. A seeded shuffle visits all six possible method orders once per six paired rounds. Methods share the exact input and prebuilt states. The timer includes Python dispatch and result construction. Hashes, correctness checks and diagnostics stay outside the timer.

The JSON retains raw round orders and nanoseconds for wall and process clocks. For each comparison, the harness first computes a ratio and signed time difference within the same document and round. It takes the median within each document, then the median across documents. In `cued_vs_lexical`, ratios above one indicate extra cued time. Ratios and latency medians are different estimators.

Intervals are nearest-rank 2.5% and 97.5% percentiles from 10,000 seed-42 bootstrap draws of whole documents. All methods, repeats and both workloads use the same document draws. The intervals describe variability across these generated documents on this host. Small document counts, competing work and shared cache state limit precision. No samples are filtered.

## What is counted

The JSON includes selector counters per workload, per-query formulas and named tensor sizes in bytes. Each query uses 62 native posting slots and two historical addresses. Native reranking compares 15,872 tokens and checks 13,950 adjacent pairs. The archive gathers 4,032 logical bytes per physical archive chunk, including the query page. The eight 16K reads traverse 3, 4, 4, 5, 4, 5, 5 and 6 chunks. Neither gate fetches another archived page.

| Additional work per positive-cutoff query | Lexical | Contiguous | Cued |
|---|---:|---:|---:|
| Filtered rank slots | 0 | 62 | 62 |
| Cached address checks | 0 | 124 | 124 |
| Cached page rows | 0 | 2 | 2 |
| Equality comparisons | 0 | 96 | 480 |
| Diagonal conjunctions at lengths 2, 4 and 8 | 0 | 0 | 420, 312, 144 |

These are logical counts, excluding framework overhead, reductions, ranking arithmetic and allocator behavior. The index is 6 MiB per state. The benchmark holds eight read snapshots (48 MiB of indices) and a terminal reference index throughout each document. The standalone full-chunk selector starts with zero prebuilt indices. Tensor sizes cover named logical payloads, including comparison masks. Shared storage and overlapping lifetimes prevent interpreting their sum as peak memory. No GPU or end-to-end speed projection is produced.

## Single-thread CPU result at 16K

[Raw synthetic observations](gate-cost-16k.json) cover eight documents, the six paired orderings and 10,000 document resamples on one shared x86-64 host. All selector equivalence checks passed. Values in the three method columns are median elapsed milliseconds.

| Work timed | Native | Suffix | Suffix or longer run | Paired ratio vs native for the last method (95% interval) |
|---|---:|---:|---:|---:|
| One 16,384-token lookup | 43.420 | 46.433 | 47.155 | 1.086 [1.071, 1.098] |
| Eight incremental reads | 4.513 | 5.788 | 6.040 | 1.337 [1.334, 1.341] |

The larger incremental penalty warrants checking launch and allocation costs before deploying this version. Keeping the same archive width and address budget still leaves extra work in each lookup. The timing excludes the model and its output head. The intervals measure variation across these documents on this host. Hardware and scheduling variation need a separate benchmark.

The reproducible selector proof for these eight documents is `e4f09900b642849147fe5049825d8b12cc1be1c4019136f11a89f9b9316cccd2`. The archived report including clocks hashes to `4733ab57e33dec774fc0130bff88980a5581d0d2e183123d6bcb4e9e90a082e0`.
