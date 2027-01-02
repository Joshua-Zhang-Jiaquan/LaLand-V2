# Shared index for a fixed local suffix

One append-only stream exposes the full lexical view of `sketch_lexical.Index(T)`
and the lexical and semantic view of `sketch_index.Index(L)` over its final
`L` tokens. The boundary `cut = T - L` stays fixed even for a partly filled
stream. Capacities satisfy `1 <= L <= min(T, 4096)` and `T <= 524288`.

## Reading the two views

From `experiments/icml2027`, use NumPy uint32 vectors of accepted token IDs and
uint64 vectors of local codes computed before emission.

```python
from sketch_shared import Index

with Index(total_capacity=len(ids), local_capacity=len(codes)) as index:
    wide, crop = index.global_view, index.local_view
    index.extend_past(ids[:index.cut])
    for p, code in enumerate(codes):
        g = wide.lexical()
        l = crop.first(code)
        wide_evidence = wide.evidence(g.ravel(), 0)
        local_evidence = crop.evidence(l.ravel(), code)
        # Make the prediction before accepting the next token.
        index.append(ids[index.cut + p], code)
```

Use `extend_past(ids)` in chunks up to the cut. Then use `append(word, code)`
or `extend(ids, codes)` for already accepted local tokens. Each chunk is
validated before mutation. The owner and global view count committed tokens
from zero. The local view is empty until the cut and uses positions relative
to the cut thereafter. Query arrays are independent copies. Close the owner
to release both views' storage.

Both views support `lexical()`, `stats(ids)` and `evidence(positions, code)`.
Evidence accepts up to 96 int32 positions in the view's own coordinates and
returns words, prior codes, matching suffix lengths and equal-bit counts.
A missing posting at -1 gives all zeros. Valid global postings require code
zero and give prior zero and 64 equal bits. Only the crop supports
`first(code)` and `second(code)` with the original semantic slices.

## Why one lexical table suffices

At depth `d` in 1, 2, 4, 8 the independent crop starts inserting when
global position `p >= cut + d`. All those insertions use the same preceding
`d` tokens in both views. In every hash bucket, the local insertion sequence
is therefore a suffix of the global sequence. Taking the eight newest
postings and then dropping those below `cut + d` keeps exactly the newest
eight eligible postings, or all eligible postings if fewer. Collisions
consume slots before exact suffix matching in both implementations. Queries
with fewer than `d` local tokens produce an empty row. Comparing exact
suffixes and subtracting the cut preserves the local order and padding.

Only local insertions write semantic buckets. They also store a uint16
inclusive count for the accepted word. A previous global occurrence before
the cut starts a new count at one. Otherwise the new count is one plus the
stored count at that previous occurrence. The global last-position table
therefore identifies both the exact local count and the local last position.
A missing local word gives `(0, -1)`. Local evidence stops at the crop boundary
even if an older suffix would extend the match globally.

## Native storage

`storage(T, L)` and the open owner's `nbytes` count the 40-byte control
block, one pair of global vocabulary arrays, the four lexical and eight
semantic tables, one uint32 history, and local codes and counts. The C++17
source checks the 64-bit layout. The Python loader verifies the source
SHA-256 and uses the same compiler flags as `sketch_index`.

```text
40 + 8 * 248070 + 32 * (4 * 32768 + 8 * 4096) + 4*T + 10*L
= 7,227,480 + 4*T + 10*L bytes
```

| T | L | Independent indexes, bytes | Shared, bytes | Saved, bytes |
|---:|---:|---:|---:|---:|
| 16,384 | 4,096 | 13,521,032 | 7,333,976 | 6,187,056 |
| 524,288 | 4,096 | 15,552,648 | 9,365,592 | 6,187,056 |

These calculated payloads include unused slots. They exclude the allocator,
runtime, compiler, model, caller buffers and query results. The comparison
covers storage for one fixed crop. It provides no timing or model evidence.

## Generated checks

Run from `experiments/icml2027` with Python, NumPy and g++.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m unittest discover -s sketch_shared/tests -v
```

The tests compare short generated prefixes byte for byte against the two
independent indexes. They cover overlapping histories, hash collisions and
eviction, chunk boundaries, clipped evidence, code and token ownership,
the maximum local count, atomic rejection and the source pin. The 524,288
row above uses the allocation formula only.
