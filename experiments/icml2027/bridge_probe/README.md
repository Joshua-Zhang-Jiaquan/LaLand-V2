# A bounded two-hop prefix selector

[The initial aggregate](evidence/initial.json) measures page recovery on fresh
synthetic prefixes. The reader receives one final ordered pair. No checkpoint,
dataset, labels, answer offset, record layout or task flags enter the selector.
No generation or training ran. Correct pages are necessary for some copy
behaviors but do not establish correct answers.

For the separate pinned training replay, see [TRAINING.md](TRAINING.md).

## Reproduction

Run from the checkout root with Python 3.12 and NumPy 1.26.4. Pytest is used
for the independent dictionary oracle and invariants.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider experiments/icml2027/bridge_probe/tests
python -m bridge_probe.probe --out /tmp/new-bridge-report.json
```

Choose an unused output path. Compare the complete `paired` object and
`timing.profile[*].totals` with the checked-in report. Timings and the Linux
`VmHWM` peak of the whole process vary by host. Five serial runs agreed on the
counts. Tests check prefix causality, streaming equivalence across 1,024-page
insertion boundaries, hash collisions, repeated keys, valid page range and
selection against a scalar oracle.

## What a lookup does

1. Store complete 16-token pages. Defer indexing the newest page, which is
   already available to the reader. Its 15 adjacent token pairs retrieve
   the last two distinct historical pages per bucket, or up to 30 postings.
2. Verify matches against the original IDs. Rank by the number of distinct
   shared bigrams plus twice the number of distinct shared trigrams. Use the
   two highest positive scores as anchors. Content order breaks ties.
3. Pool adjacent pairs from the anchors and remove every pair in the query.
   Probe up to 16 buckets shared by at least two pages, starting with the
   lowest page count. Fetch at most 32 additional postings. Both anchors
   can rank all staged pages. An anchor cannot choose itself.
4. A bridge score adds the anchor's query match to its residual match with
   another page. The latter uses only bigrams absent from the query and
   trigrams whose two bigrams are absent. Choose a bridge only if its score
   strictly beats the sum of the best direct scores. Otherwise retain the
   direct pair. Fill empty slots with recent pages or -1 for missing history.

The two search stages touch IDs only. A model using this selector would commit
the chosen pair once before any K/V read or memory subtraction. Refinement
passes must reuse that pair. Candidate recall counts explicit postings only,
without credit for recency fallback. The reference API accepts complete pages
and assumes its caller supplies only the eligible prefix.

## Paired synthetic evidence at 16,384 positions

Each count is the number of streams out of 128 with **all** required pages in
the two chosen slots, ignoring order. The shared alphabet, variable key
lengths (4–8), variable response lengths (3–6), random record locations,
common background fragments and competing chains are generated in
[fixtures.py](fixtures.py). Seeds run from 40400 through 40527. The lexical
control reconstructs the existing recency-weighted unigram and bigram policy
offline. The direct variants use two or four postings per query bigram.
Numbers in column headings give maximum posting reads.

| Condition | Lexical 62 | Direct 30 | Direct 60 | Bridge 62 | Bridge nominations |
|---|---:|---:|---:|---:|---:|
| Related key | 0 | 0 | 0 | 128 | 128 |
| Switch to the other key | 0 | 0 | 0 | 128 | 128 |
| Move key, records and query | 0 | 0 | 0 | 128 | 128 |
| Competing key differs by one token | 0 | 0 | 0 | 97 | 128 |
| Switch that one token | 0 | 0 | 0 | 97 | 128 |
| Competing link differs by one token | 0 | 0 | 0 | 126 | 126 |
| Copy an irrelevant query fragment | 0 | 0 | 0 | 37 | 128 |
| Displace both postings for every link pair | 0 | 0 | 0 | 0 | 0 |
| Split link across pages | 0 | 0 | 0 | 0 | 0 |
| Small shared vocabulary of 128 | 0 | 0 | 0 | 125 | 125 |
| No second link, anchor only required | 128 | 128 | 128 | 128 | 128 |
| One direct page | 128 | 128 | 128 | 128 | 128 |
| Two direct pages sharing the same key | 128 | 128 | 128 | 111 | 128 |

Both query variants were correct on 128/128 standard pairs and 97/128
one-token contrasts. Every related pair was still recovered after moving the
query and permuting history. The absent-link condition changed the direct
page set 3/128 times. It cannot demonstrate abstention because this design
always returns a pair when available. The report gives 10,000 paired bootstrap
draws of the difference in all-page hit rates against each control. Degenerate
intervals at 0 or 1 describe the sampled outcomes only. Reused seeds across
conditions must not be pooled as independent streams.

The two-direct regression is consequential. A competing record also contains
one of the values, so matching that value can displace a second direct record.
The ranker recovered both correct nominations in all cases. The failures under
overwritten postings or a split link arise earlier and cannot be repaired
by reranking. Bigrams can miss a bridge supported by a single token.
Even correct selection leaves an open question about how a reader binds a
query to the reply when those pages share no query tokens.

## Resource bounds

One row uses 262,144 buckets with two uint16 page postings (1 MiB), uint16
page counts (0.5 MiB) and a fixed array of 524,288 int32 token IDs (2 MiB).
The newest page is never indexed until another page arrives, so the maximum
posting ID plus one and frequency both fit in 32,767. Ingest validates
18-bit nonnegative IDs. It sorts and deduplicates up to 15,360 events per
tile. Lookup needs no scan over the prefix. The raw ID archive scales linearly
if extended beyond this fixed cap, which would require new bounds.

At most 62 posting slots, 30 bucket counts, 62 historical raw pages (3,968
bytes) and the query page are read per lookup. At most 30 direct and 124
residual comparisons each inspect a 15×15 bigram matrix with 14×14 adjacent
conjunctions. These are logical ceilings. They exclude small array sorts,
index maintenance, Python overhead and downstream model work. Equal posting
counts do not equalize compute with a one-hop route.

| Positions | Complete pairs / 16 | Build ms | Query median µs | Query p95 µs |
|---:|---:|---:|---:|---:|
| 16,384 | 16 | 1.959 | 272.9 | 433.8 |
| 65,536 | 16 | 6.507 | 301.6 | 511.4 |
| 131,072 | 16 | 12.321 | 387.2 | 536.3 |
| 262,144 | 16 | 24.204 | 415.9 | 579.9 |
| 524,288 | 14 | 47.897 | 449.2 | 597.8 |

Each size uses 16 generated streams (70100–70115), 16 identical warm queries
per stream and single-thread CPU process time. The median build includes
initialization. The 55.1 MiB process peak includes Python, NumPy, fixtures
and all controls. Larger prefixes fill more buckets and increase lookup time
within the fixed work bound. This sample gives little precision at 524K.
There are no accelerator kernel, packed-training or end-to-end serving
measurements here.

## Guarded reranking on fresh prefixes

[The second report](evidence/guarded.json) records a retrospective negative
control on the first 128 streams, followed by a distinct exploratory sample
with seeds 51000–51127. On the original two-direct examples all 17 misses
selected the page sharing the competing value. Replacing that one page with
fresh background recovered all 17 without losing another pair.

Run `python -m bridge_probe.guarded --out /tmp/new-guarded-report.json` under
the same environment. The selector accepts a `policy` argument. The default
`score` preserves the initial rule. Two changes are ablated independently.

- `protect` keeps both positive direct matches whenever they cover exactly
  the same set of query bigrams. This short-circuits the second search.
- `trigram` prioritizes a chain with at least one residual trigram. If several
  chains qualify, use the highest combined score. If none qualifies, retain
  the direct match.
- `guarded` applies protection first and then trigram preference. All policies
  obey the original memory and posting ceilings. A chosen chain can now have
  a lower scalar score than the direct pair.

| Fresh 16K condition | Lexical | Direct | Score | Protect | Trigram | Guarded |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary related key | 0 | 0 | 128 | 128 | 128 | 128 |
| Switch to the other key | 0 | 0 | 128 | 128 | 128 | 128 |
| Move records and query | 0 | 0 | 128 | 128 | 128 | 128 |
| Both one-token-different queries correct | 0 | 0 | 100 | 100 | 128 | 128 |
| Competing link differs by one token | 0 | 0 | 128 | 128 | 128 | 128 |
| Repeated irrelevant fragment | 0 | 0 | 39 | 39 | 128 | 128 |
| Two direct pages sharing one key | 128 | 128 | 111 | 128 | 0 | 128 |
| Same, with value-sharing competitor removed | 128 | 128 | 128 | 128 | 128 | 128 |
| Single direct page | 128 | 128 | 128 | 128 | 128 | 128 |
| Shared vocabulary of 128 | 0 | 0 | 126 | 126 | 126 | 126 |
| Overwritten postings | 0 | 0 | 0 | 0 | 0 | 0 |
| Split link | 0 | 0 | 0 | 0 | 0 | 0 |
| Legitimate two-token link | 0 | 0 | 94 | 94 | 0 | 0 |
| Two keys, require both direct pages | 128 | 128 | 84 | 84 | 0 | 0 |
| Identical two keys, require one chain | 0 | 0 | 21 | 21 | 66 | 66 |

Guarding improved repeated-fragment hits by 89/128 (paired bootstrap 95%
interval +60.9 to +77.3 percentage points). It also lost all 94 previously
successful short links despite nominating the pair in 125/128 streams. The
last two rows use byte-identical observations and require three distinct
pages between them. No deterministic two-slot selector can satisfy both at
once. Guarded lookup changed the direct set on 0/128 absent-link probes.
The raw counts do not establish a universal policy preference.

A separate 32-stream trial (81100–81131) alternated score and guarded query
order, with eight calls per policy and stream. Both recovered 32/32 pairs at
each length from 16K through 262K and 27/32 at 524K. Every anchor was nominated
at 524K. Only 27 replies were nominated. Guarded median and p95 CPU times
were 463 and 607 µs at 524K, compared with 458 and 606 µs for score.

## Vary hash capacity with the same 62 posting reads

[The width sweep](evidence/width.json) changes only the bucket count in the
guarded policy. Reproduce it with `python -m bridge_probe.width --out
/tmp/new-width-report.json`. All widths keep two postings per key and the
same 18-bit ID representation. To diagnose misses after selection, an offline
scorer checks whether an exact dictionary would have retained any supporting
bigram. This check is excluded from lookup timing.

| Bucket bits | Total state | Earlier 524K | Fresh 524K | Overwritten 524K | Fresh 16K |
|---:|---:|---:|---:|---:|---:|
| 18 | 3.5 MiB | 41/48 | 118/128 | 0/32 | 128/128 |
| 19 | 5 MiB | 45/48 | 126/128 | 0/32 | 128/128 |
| 20 | 8 MiB | 47/48 | 128/128 | 0/32 | 128/128 |

The earlier 48 streams combine the first two scaling samples. Seven misses
with 18-bit buckets all lost older replies to bucket collisions. The fresh
524K streams (90300–90427) had two missing anchors and eight such collisions
at 18 bits. Widening to 20 bits gained ten hits (paired bootstrap 95% interval
+3.9 to +12.5 percentage points). Average staged pages fell from 35.5 to 19.9.
Median CPU process time over four calls per stream went from 525 to 475 µs.
The adversarial streams (90428–90459) add true repeats of each link bigram.
Every width loses these under a last-two rule. Shorter streams (90460–90587)
showed no hit-rate change.

**Frozen for subsequent coverage measurement** is
`PrefixIndex(bucket_bits=20).extend(prefix).select(policy="guarded")`.
This choice spends 6 MiB on the table and 2 MiB on raw IDs per row. It was
selected using synthetic outcomes and has no measured language or exact-answer
advantage. The original 18-bit score policy remains the default so the
initial experiment is reproducible.
