# Compact one-, two- and three-ID postings

[Registered design](DESIGN.md) · [CPU measurements](TABLES.md) · [Baseline](../backoff_state/lookup.py)

The index stores observed successors for all three key lengths in one
append-only stream. It uses 8 MiB of fixed arrays, plus eight bytes for
position and limit and a 108-byte result buffer. The NumPy reference uses
20,961,208 array bytes at a 524,032-ID prefix. The compact reader reserves
its full capacity even for small prefixes. Python object overhead, the
library, caller inputs and temporary allocations are separate.

## Use

A C++17 compiler and NumPy are required. Build once in a fresh owner-only
temporary directory. The caller may specify an existing directory with
`built(parent=...)`. No existing library is accepted. Use one owner at a
time for each reader. Do not mutate the input concurrently during prefill.

```python
from short_index import Index, built

with built() as library:
    with Index(prefix, library=library) as reader:
        for i in range(256):
            candidates = reader.lookup()
            recent = reader.lookup(left=cut)
            y = accept(candidates)  # application supplies a Python int after lookup
            reader.append(y)
        assert reader.position == len(prefix) + 256
        reader.reset(another_prefix)
```

The prefix is a one-dimensional `<u4` NumPy array with 4–524,032 IDs below
248,070. Noncontiguous or misaligned inputs may incur a temporary copy.
The index owns its ID history after prefill. Lookup returns three tuples of
up to four `(position, successor)` pairs, newest first. Each lookup reads
only the visible prefix. The optional left boundary applies to the start of
the matched key. Repeated successors retain their multiplicity. Append even
on a closed lookup gate. Reset is transactional and briefly allocates a
second index. Close is idempotent.

For a separately authorized parity replay, inject only the single-argument
factory into a private copy of the original verifier. This retains its exact
gate, crops and independent prefix scans. The original implementation's
source fingerprint does not authenticate this adapter. Pin this code,
compiler flags and dependencies separately.

```python
from backoff_state import lookup
from confirmation_training.binding import bind
from short_index import built

with built() as library:
    verified = bind(lookup.verified, Index=library.index)
    full, buffer = verified(prefix, observed, gates, cut)
```

At insertion p the current token becomes the visible successor. Each of
the three posting links points strictly backward. The first possible
position is one, so link zero ends a chain. Comparing the original 18-bit
ID sequences resolves every hash collision. No lookup inserts a successor.
Append is constant work. Prefill clears 524,288 head slots and processes
the prefix once. Worst-case lookup at length n visits at most four unigram
postings, n−2 bigram postings and n−3 trigram postings. The single-bucket
test includes a full-length miss. The 256-append cap applies to each prefix,
with no ring wrap or eviction.

## Reproduce

Run from `experiments/icml2027` in a Linux environment with g++ and NumPy.
The recorded worker used Python 3.12.3, NumPy 1.26.4 and g++ 13.3.0. Its
process peak RSS was 76,168 KiB. The benchmark builds a new library. The
table verifier recomputes the original Python queries, checks commitments,
source pins, alternating order and clock fields, then derives the medians.

```sh
ulimit -v 200000
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s short_index/tests -v
python -B -m short_index.table short_index/result.json \
  --sha256 8b5752758039cf323d047511c529c352b93c1172cdeca8a8ad9b76ec8c037540
python -B -m short_index.bench > "$OUT"
python -B -m short_index.table "$OUT" --sha256 "$(sha256sum "$OUT" | cut -d ' ' -f 1)"
```

Set `OUT` to an unused local file before collecting a fresh run. Paired
process CPU ratios are more informative on this shared host than the
elapsed ratios. Elapsed timings include large interruptions, including
a slower packed trial during the duplicate online stage. Raw timings
cannot be reconstructed from commitments. Stream construction, compilation,
result checks, the terminal lookup, teardown, the four-ID gate, scoring and
the model are outside the timed regions. The measurements establish no
end-to-end inference speed or quality change.
