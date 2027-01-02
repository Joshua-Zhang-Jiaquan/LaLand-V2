# Lexical index for the frozen L reader

This C++17 index stores accepted token IDs, four suffix tables and per-word counts and latest positions. It has no semantic lookup method, contextual code buffer or semantic tables. The Python binding reuses input validation and compiler flags from [the original index](../sketch_index). It verifies the C++ source digest and compiles those bytes in a temporary directory on first construction.

```python
import numpy as np
from sketch_lexical import Index, storage

ids = np.array([7, 3, 7], np.uint32)
codes = np.broadcast_to(np.uint64(0), ids.shape)
with Index(4) as index:
    index.extend(ids, codes)
    positions = index.lexical()
    words, prior, lengths, agreement = index.evidence(positions.ravel(), 0)
    counts, last = index.stats(words)
    assert index.position == 3 and index.nbytes == storage(4)
    index.append(3, 0)
```

For [the frozen lookup](../sketch_trial/addresses.py), bind only its global `Index` to `sketch_lexical.Index`, use mode `L` and pass an all-zero uint64 vector matching the uint32 token vector. A broadcast scalar works. Nonzero codes are rejected before mutation. Query before appending each accepted word. The caller must supply causal native scores.

The rows cover suffix lengths 1, 2, 4 and 8, newest first. Each bucket retains eight positions including collisions. Reads filter exact suffix matches after eviction and pad with −1. Evidence accepts up to 96 int32 positions and measures matching suffixes up to 16 tokens. It returns zero prior codes and agreement 64 for valid positions, zero for padding. Mode L then clears agreement. Counts and latest positions cover the entire accepted prefix.

## Native storage

On the registered 64-bit layout the payload is `6,178,880 + 4 × capacity` bytes. This includes a 16-byte header, 248,070 pairs of four-byte counts and latest positions, four tables of 32,768 buckets of eight four-byte positions, and the token buffer. Capacity ranges from 1 to 524,288. At the upper bound the payload is 8,276,032 bytes, saving 5,242,888 bytes relative to the full index with zero codes. This calculation excludes allocator overhead, bindings, input and output arrays, compiler and surrounding reader state.

From `experiments/icml2027` run the generated tests with NumPy and g++ installed.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m unittest discover -s sketch_lexical/tests -v
```

The longest test stream has 384 tokens. The capacity formula is checked at 524,288 without a long run. These tests verify the index and mode-L address fields. They do not measure end-to-end performance.
