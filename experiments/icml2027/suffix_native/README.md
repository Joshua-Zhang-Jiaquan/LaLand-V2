# Bounded native continuation index

The optional C++17 index implements the [Python continuation lookup](../suffix_cache/index.py) for finite-width token IDs. The [protocol](DESIGN.md) was committed at `e39812d` before implementation and timing. The existing evaluator remains unchanged. All parity checks and timings use generated IDs.

## Semantics and integration

Include [index.hpp](index.hpp) in a 64-bit C++17 program. Create one index per stream and serialize access, including destruction. In the following loop the returned candidates depend only on the observed prefix.

```cpp
suffix_native::Index history(65536);
for (auto token : observed_ids) {
    const auto hits = history.lookup();
    for (std::size_t i = 0; i < hits.count; ++i) {
        const auto& x = hits.items[i];
        consume(x.position, x.token, x.length);
    }
    history.append(token);
}
```

Each result contains up to four most recent exact four-ID matches, newest first. Positions are absolute zero-based positions of already observed successors. Their individual match lengths extend leftward to at most 16 IDs, clipped to the current window. Overlaps and repeated successor tokens are valid. The caller handles any later ranking, normalization or abstention. Only append actual observed IDs. The index never sees the successor whose prediction is being requested.

Horizon `H` ranges from 16 through `2**32 - 1`, subject to available memory. Token IDs are unsigned 64-bit integers. The append counter rejects overflow. The optional [Python binding](native.py) requires an explicit local shared library. The following example builds it in a fresh temporary directory. Use a fresh index for each independent document.

```python
from tempfile import TemporaryDirectory
from suffix_native.build import binding
from suffix_native.native import Index, Library

with TemporaryDirectory() as temp:
    lib = Library(binding(temp))
    with Index(16, library=lib) as index:
        index.extend([1, 2, 3, 4, 7, 1, 2, 3, 4])
        assert index.lookup() == ((4, 7, 4),)
        index.append(9)
        assert index.position == 10
```

Python prefill uses batches of at most 4,096 IDs. Earlier batches stay committed if a later input is invalid. The ctypes boundary releases the GIL, so do not concurrently call a shared instance or close it during use.

## Fixed storage and exact collisions

The index allocates `8H` bytes for raw IDs, `4H` for bucket heads and `16H` for posting records. A record's own ring slot identifies the newest successor of a distinct four-ID key. Its four entries identify the next colliding key and up to three older successors. The hash only chooses a bucket. Every search compares the original four IDs and every returned posting is checked again against the current prefix.

Before the oldest token is overwritten, its outgoing four-ID key loses the successor four positions later. That successor is either the oldest retained occurrence or has already been displaced by four newer ones. It expires before any of those newer ones, so eviction never requires recovering a fifth posting. The steady-state operations take expected constant time with well-distributed keys. A deliberately colliding stream can require linear traversal of the bucket chain. The tests force every key into the same bucket to check correctness during promotion and expiry.

On the measured ABI the array payload is exactly `28H` bytes and the index object adds 40 bytes. A returned result occupies 104 bytes. Successful C++ lookups and appends use no further heap allocations. These counts exclude allocator bookkeeping, Python wrappers, stack temporaries and any model state.

| H | Array bytes | Benchmark input bytes | Streaming steps |
|---:|---:|---:|---:|
| 4,096 | 114,688 | 557,056 | 65,536 |
| 16,384 | 458,752 | 655,360 | 65,536 |
| 65,536 | 1,835,008 | 1,048,576 | 65,536 |
| 524,288 | 14,680,064 | 8,388,608 | 524,288 |

## Single-core measurements

[Raw intervals and hashes](result.json) cover one warmup and seven measured trials per case on an Intel Xeon CPU Max 9462, CPU 0, niceness +15, g++ 13.3.0 at `-O3`, with a 384 MiB address-space limit. Each case used its own process. Fill times cover H appends. Streaming times include one lookup, checksum consumption of all fields and one append per step. The harness measures construction separately and excludes input generation, C++ destruction, compilation, Python calls and verification. Peak RSS is each process's Linux `VmHWM` after all trials, including input, runtime and allocator costs.

| H | Stream | Fill median ms | Stream median ms | Stream min–max ms | Stream median CPU ms | M steps/s | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | uniform | 0.055 | 2.916 | 2.908–2.923 | 2.916 | 22.47 | 4.07 |
| 4,096 | doubled | 0.053 | 3.193 | 3.172–3.484 | 3.192 | 20.53 | 4.07 |
| 4,096 | cyclic | 0.033 | 6.521 | 6.347–31.610 | 6.506 | 10.05 | 4.05 |
| 16,384 | uniform | 0.256 | 3.067 | 3.045–3.171 | 3.067 | 21.36 | 4.64 |
| 16,384 | doubled | 0.226 | 3.301 | 3.257–3.304 | 3.300 | 19.86 | 4.48 |
| 16,384 | cyclic | 0.132 | 6.359 | 6.242–103.381 | 6.359 | 10.31 | 4.43 |
| 65,536 | uniform | 1.160 | 3.415 | 3.398–3.463 | 3.415 | 19.19 | 6.36 |
| 65,536 | doubled | 0.944 | 3.453 | 3.392–31.599 | 3.452 | 18.98 | 6.19 |
| 65,536 | cyclic | 0.524 | 6.228 | 6.193–6.375 | 6.227 | 10.52 | 6.21 |
| 524,288 | uniform | 15.716 | 101.049 | 96.140–144.067 | 64.629 | 5.19 | 25.38 |
| 524,288 | doubled | 12.079 | 87.785 | 42.970–95.249 | 45.204 | 5.97 | 25.32 |
| 524,288 | cyclic | 4.345 | 82.959 | 51.270–87.674 | 51.205 | 6.32 | 25.46 |

Uniform streams returned no candidates. Copying the first 32 IDs over the second 32 of each 64-ID group produced matches on 29 of every 64 steps. The period-257 cyclic stream returned four candidates at every measured step. The measured intervals show substantial variability on this shared CPU. For example, a 16,384-token cyclic run took over 103 ms despite a median around 6.36 ms. All intervals were retained. Rates describe the C++ operator on these inputs only. They establish no language-quality gain, useful context length, Python speedup, GPU performance or end-to-end serving latency.

## Reproduction

Run from the repository root on 64-bit Linux with Python 3.10+ and g++ supporting C++17. No third-party Python packages are required.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
P=experiments/icml2027/suffix_native
ulimit -v 393216
nice -n 15 python -B -S -m unittest discover -s "$P/tests" -v
nice -n 15 python -B -S -m suffix_native.bench --verify "$P/result.json"
nice -n 15 python -B -S -m suffix_native.trace
```

Seven tests passed, including tuple-by-tuple comparisons against Python through wrap at every reported horizon, forced collisions and non-power-of-two windows. The quick verifier checks the benchmark source hashes, case inventory, exact payload sizes and timing summaries. The independent Python replay regenerated all 12 measured traces and matched active counts, candidate counts and checksums for 2,162,688 streaming positions. Checksums supplement the direct tuple comparisons.

For a fresh measurement, redirect `nice -n 15 python -B -S -m suffix_native.bench` to a new file outside the package, then use `--verify` with that file. The recorded evidence stays fixed.
