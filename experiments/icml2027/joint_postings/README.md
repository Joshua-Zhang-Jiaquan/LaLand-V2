# Exact and short-key postings from one accepted stream

[Design](DESIGN.md) · [C++17 reader](index.cpp) · [NumPy interface](__init__.py) · [Generated tests](tests/test_joint.py)

This optional CPU index shares the token array between the [four-ID suffix lookup](../suffix_packed/README.md) and [three shorter keys](../short_index/README.md). The caller still owns the predictor, posterior states and decision to accept the next token. No existing entry point changes.

## Use

Build from source with a trusted local `g++` and toolchain. `built(parent=...)` creates a fresh private subdirectory. Reuse its library for multiple independent streams and close the readers before leaving that context. Never call, reset or close an index concurrently.

```python
import numpy as np
from joint_postings import built

prefix = np.array([1, 2, 3, 4, 9, 1, 2, 3, 4], dtype="<u4")
with built() as lib, lib.index(prefix) as r:
    exact, short = r.lookup()
    assert exact == ((4, 9, 4),) and short == ((), (), ())
    assert r.lookup(left=1) == ((), (((4, 9),),) * 3)
    assert r.lookup(short_left=1) == (exact, short)
    r.append(9)
    assert r.position == len(prefix) + 1
```

Pass a one-dimensional NumPy `<u4` array of 4 through 524,032 accepted IDs. The index owns the resulting state. Appending one Python integer from 0 through 248,069 commits it to all four histories. Perform that append once per accepted token, after scoring, including on exact hits. At most 256 appends are allowed. A terminal lookup is available after the last append. `reset(prefix)` validates a new reader before retiring the old one. Failed input validation leaves the old position and postings intact.

* `lookup()` first returns the newest four exact postings as absolute position, successor and match length triples. Each match extends left up to 16 IDs. The caller determines the winners. An exact hit suppresses all three short queries. On a miss the short result holds three tuples in key-length order, each with up to four newest position and successor pairs. Overlaps and duplicate successor IDs keep their multiplicities.
* `lookup(left=k)` requires every key and its extension to start at or after k. The gate uses this crop. `lookup(short_left=k)` leaves the full four-key gate intact and applies k only to fallback. When both edges are specified, require 0 ≤ left ≤ short_left ≤ position.
* `short(left=k)` ignores the local gate. Use it on a donor stream only when the recipient's gate authorizes the lookup. `last_probes` gives the nodes examined on the last read in key-length order 1, 2, 3, 4.

## Payload and limits

| Initial IDs | Capacity including arrivals | Array bytes |
|---:|---:|---:|
| 3,840 | 4,096 | 65,536 |
| 16,128 | 16,384 | 262,144 |
| 16,384 | 16,640 | 266,240 |
| 524,032 | 524,288 | 8,388,608 |

`array_bytes(capacity)` computes the formula without a stream. Every 12-byte record packs one 18-bit ID and four 19-bit predecessor positions into three unsigned words. The four head tables together use 16 × floor(capacity / 4) bytes. At maximum capacity this replaces 12 MiB of separate arrays with 8 MiB. `r.storage_bytes` adds a 24-byte native control and 176-byte reusable result to `r.array_bytes`. These counts exclude Python objects, copied results, the library and allocator overhead. An unaligned or strided prefix can require temporary conversion. Reset may briefly hold two indices.

Construction takes linear work and each append updates at most four heads. A lookup checks the real IDs of every candidate. Unrelated colliding keys remain in the chain. With n visible IDs, a joint miss can visit up to 4n − 10 nodes without cropping. The forced collision test reaches 16,374 visits at n = 4,096. An exact hit visits only the four-key chain and may extend four matches by twelve symbols each. There is no CPU speed, neural performance or deployment claim.

## Reproduce

Run in `experiments/icml2027`. The two test builds use temporary subdirectories within the package. No saved binary is required.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s joint_postings/tests -v
```

Nine generated tests passed. The ordinary and forced-collision libraries agreed with independent visible-prefix scans at all 257 positions for both 4K and 16K capacities. The tests also check the original Python indices, all binary prefixes of lengths four through eight under every crop, separate donor queries, invalid operations, link packing across position 16,384 and reset ownership. Compile-time checks isolate and complement each of the 94 used bits. The maximum-width memory figure is arithmetic only. No 524K stream or real data was used.
