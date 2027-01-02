# Exact short-key postings for generated 524K streams

Freeze the design before measuring. Compare a new CPU index against
[backoff_state.lookup.Index](../backoff_state/lookup.py). Keep the original
four-ID gate, scoring and posterior outside the index. This study makes no
model, evaluation, deployment or accelerator claim.

## State and work

Accept a one-dimensional NumPy `<u4` prefix of length 4 through 524,032.
Valid IDs are 0 through 248,069. Allow exactly 256 further accepted Python
integer IDs, including appends on closed gates. Lookup sees only the current
accepted prefix. An entry for key length j stores an observed successor at
absolute zero-based position p, with key IDs at [p−j, p). Return up to four
newest exact matches per length in order 1, 2, 3. Repetitions and overlapping
occurrences count separately. A crop keeps p−j at or above its left edge.
Each reset starts a new independent stream and clears the append budget.

At full width reserve 524,288 uint32 IDs and one uint64 link word per
position. Pack three 19-bit strictly earlier posting positions per word.
Zero is a safe sentinel since p ≥ j ≥ 1. The unigram table uses 262,144
direct uint32 heads. Bigram and trigram tables each use 131,072 hashed
uint32 heads. These arrays sum to **8 MiB** per reader. Report the small
additional control and output storage separately. Never retain the caller's
prefix. A transactional reset may briefly require a second reader.

Each append inserts at most three links with bounded work. Construction
zeros the heads and inserts the visible prefix once. Walk each bucket newest
first, compare the actual IDs and stop at four matches or the first ineligible
position. Unigrams need at most four probes. In the worst case both hashed
chains can require a linear scan, up to n−2 and n−3 probes at prefix length
n. Appends never traverse a chain. Forced single-bucket tests must preserve
ordering, multiplicity and cropping. Reject invalid inputs without consuming
a position. Verify input ownership, reset, future isolation and the terminal
lookup at 524,288.

## Paired CPU measurement

Use one CPU thread, freshly compiled C++17 and the existing NumPy reader,
both through the Python lookup and append API. For each of the following
streams generate 524,288 IDs with NumPy PCG64 seeded by [42, stream number].
Use high-exclusive integer draws from zero, dtype `<u4`.

| Number | Stream | Draws |
|---|---|---|
| 0 | Ordinary | Independent IDs below 248,070 |
| 1 | Duplicate | 262,144 IDs below 248,070, then repeat the entire half |
| 2 | Concentrated | Independent IDs below 8 |

Discard one warmup pair on each stream. Record eight paired trials, alternating
the first path for four trials in each order. Every trial builds a fresh reader.
Measure process CPU and elapsed nanoseconds separately for construction on
the first 524,032 IDs and for the next 256 lookup-before-append calls.
Materialize the ordered tuples on every lookup, independent of any gate.
Compare all results and one final untimed lookup against the original reader.
Exclude generation, compilation, shared library loading, result checks and
teardown from both clocks. Store only timing pairs, commitments and counts.
Report medians of times and paired reference-over-new ratios, ranges and wins.
Compare array payloads. Python object sizes, transient sorting and caller-owned
inputs are outside the array comparison. Distinguish warm CPU throughput from
end-to-end inference, real prefix distributions or adversarial guarantees.
