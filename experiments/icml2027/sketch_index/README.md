# Fixed posting tables for lexical and two-pass lookup

This C++17 index stores token IDs, their pre-emission 64-bit context codes and token-level statistics. Probes return addresses. A bounded read then resolves selected addresses directly from the same history. The caller owns the model, the construction of each code, filtering for a particular task and the ranking of candidates.

## Serial interface

Run from `experiments/icml2027` with NumPy and a local C++17 compiler. The first `Index` in a process compiles the SHA-256-pinned source with `g++` in a fresh private temporary directory. The loaded library is reused in that process. Importing the package and calling `storage()` need no compilation.

```python
import numpy as np
from sketch_index import Index, storage

ids = np.array([20, 2, 20], dtype=np.uint32)
codes = np.array([7, 9, 7], dtype=np.uint64)
with Index(max_length=16) as index:
    index.extend(ids, codes)
    assert index.position == 3
    lexical = index.lexical()    # int32[4, 8], no semantic probes
    first = index.first(9)       # int32[8, 8]
    assert np.array_equal(lexical, first[:4])
    assert first[0, 0] == 1      # token 2 followed the earlier 20
    second = index.second(10)    # int32[4, 8]
    addresses = np.concatenate((first, second)).ravel()
    words, prior, exact, agreement = index.evidence(addresses, 9)
    assert (words[0], prior[0], exact[0], agreement[0]) == (2, 9, 1, 64)
    counts, last = index.stats(ids)
    assert counts.tolist() == [2, 1, 2] and last.tolist() == [2, 1, 2]
    index.append(2, 9)
    assert index.nbytes == storage(16)
```

Positions are zero-based, and `-1` pads missing results. Check that an address is nonnegative before indexing a NumPy array. Duplicates across rows are preserved. Each probe and each stats call returns independent arrays. Counts use `uint32`. Latest positions use `int32`, with `-1` for an unseen word.

Use `lexical()` on its own to read only the four lexical rows. Its native entry point passes the token IDs, cursor and lexical tables to a helper with no access to semantic tables or codes. The result equals `first(code)[:4]` for any valid code. The example calls both to check parity. A caller needing the eight first-pass rows should call only `first` to avoid duplicate work.

Before predicting token **t**, provide a code derived solely from the preceding context. Once the token is accepted, `append(word, code)` stores position **t** using the same pre-emission code. A second probe may use a different code. Only the first code is stored. The index cannot verify the caller's causal construction of codes.

For a precomputed suffix, `trace(ids, codes)` returns `int32[n,8,8]`. Passing `trace(ids, codes, second_codes)` returns that array and an `int32[n,4,8]` array. For each row the requested lookups precede the append. Both forms commit the entire suffix. Use scalar calls for decisions that depend on intermediate statistics or first-pass outputs unavailable in advance.

Token IDs lie in `[0, 248070)`. Codes lie in `[0, 2**64)`. Vector inputs must be one-dimensional native-endian NumPy arrays, `uint32` for IDs and `uint64` for codes. Slices can be read-only. Noncontiguous or misaligned inputs may require a temporary copy. A bad ID, length mismatch or capacity error rejects the complete chunk before any insert. One thread owns each handle. Keep inputs stable during calls. Use a context manager or call `close()` when finished.

## Reading evidence at the current prefix

Call `evidence(positions, code)` **before** appending the current token. Pass one native `int32` vector of up to 96 addresses and the **original** 64-bit pre-emission code, including for addresses found on the second pass. For each valid position **p** at prefix length **t**, the four independent vectors preserve order and duplicates.

| Vector | Type | Value |
|---|---|---|
| Word | uint32 | Committed ID at p |
| Prior code | uint64 | Pre-emission code saved at p |
| Exact | int32 | Longest identical suffix immediately before p and t, capped at min(16, p) |
| Agreement | int32 | Number of equal bit positions across the two 64-bit codes |

The sentinel `-1` gives four zeros. Keep the original mask because zero can be a real word or code. All other addresses must satisfy `0 <= p < t`. The read accepts any committed position, including one evicted from a different channel. It performs at most 16 direct token comparisons per address and leaves the cursor unchanged.

Use scalar probes followed by `evidence` at each step of a streaming ranker. A completed `trace` has already advanced the history through the suffix. Calling `evidence` then would compare against the end of that suffix and could expose future tokens to earlier decisions.

For serial evaluation, obtain all features at the same prefix length **t**. Read word statistics using `stats(words[positions >= 0])` with flat addresses. If a second query depends on first-pass evidence, keep the first results and resolve only the additional 32 addresses. Freeze the predictive distribution before reading the target. Score the observed token, update any posterior for the next step, then append once with the original code. A lexical-only ranker should ignore the prior code and bit agreement fields.

For comparable timing, start each path with a fresh index and the same prefix. Measure construction and prefill separately. Include each required query, evidence read, statistic, ranking operation, score, posterior update and append in the serial suffix time. Charge any code generation or model work to the path that needs it. Use paired CPU and wall clocks, and report model-free index timings separately from end-to-end timings.

## Bucket definitions

For each committed token, four lexical tables use the preceding 1, 2, 4 and 8 tokens respectively when enough history exists. Start with `h = 2166136261` and process whole token IDs newest first with `h = (h ^ token) * 16777619`. Arithmetic wraps modulo 2³². For each length, take a copy of the resulting hash, apply the MurmurHash3 32-bit finalizer and keep its low 15 bits. The finalizer applies xor-shifts by 16, 13 and 16, multiplying by `0x85ebca6b` and `0xc2b2ae35` respectively between shifts. The [reference](reference.py) computes each suffix separately.

Bit 0 is the least significant bit of a code. Each semantic key collects 12 consecutive bits, wrapping from bit 63 to bit 0. The starting bit is the low bit of the key.

| Result rows | Key | Buckets per table |
|---|---|---:|
| First 0–3 | Lexical lengths 1, 2, 4, 8 | 32,768 |
| First 4–7 | Bits starting at 0, 16, 32, 48 | 4,096 |
| Second 0–3 | Bits starting at 8, 24, 40, 56 | 4,096 |

Every bucket keeps eight most recent positions in descending order. Lexical probes verify the complete suffix at every returned address and compact the survivors. A hash collision can evict a genuine match. The probe never rescans discarded entries. Semantic probes report all positions in the selected bucket. Their codes need agree only on that slice.

## Cost per prediction

Each eligible lexical row reads one bucket, for up to four buckets and 32 positions. The shared hash processes at most eight token IDs. Full suffix checks across all four rows compare at most 8 × (1 + 2 + 4 + 8) = 120 token pairs. Each semantic pass reads four more buckets. The following upper bounds assume one evidence read per returned slot, including padding and duplicate addresses.

| Selected probes | Lexical buckets | Semantic buckets | Address slots | Address bytes | Evidence bytes | Extra exact-match comparisons |
|---|---:|---:|---:|---:|---:|---:|
| `lexical()` | 4 | 0 | 32 | 128 | 640 | 512 |
| `first(code)` | 4 | 4 | 64 | 256 | 1,280 | 1,024 |
| `first(code)` and `second(query)` | 4 | 8 | 96 | 384 | 1,920 | 1,536 |

These are bounds on lookup work and output array payloads. Evidence also fetches stored codes and computes bit agreement for valid positions, even if a lexical-only ranker discards those fields. All paths use the same persistent storage and maintain all channels on append, writing up to four lexical and eight semantic postings per token.

## Storage

All payload allocations are fixed at construction. For a configured capacity **C** between 1 and 524,288, the LP64 layout uses the following bytes.

| Object | Formula | At maximum capacity |
|---|---:|---:|
| Committed IDs and codes | 12 × C | 6,291,456 |
| Per-token counts and last positions | 8 × 248,070 | 1,984,560 |
| Lexical positions | 4 × 32,768 × 8 × 4 | 4,194,304 |
| Semantic positions | 8 × 4,096 × 8 × 4 | 1,048,576 |
| Native control | Two 32-bit counters and two pointers | 24 |
| **Total** | **12 × C + 7,227,464** | **13,518,920** |

`storage(C)` and the open index's `nbytes` include the 24-byte control block. `array_bytes(C)` counts arrays alone. The maximum native payload is approximately 12.893 MiB. This is a layout calculation. Python objects, allocator metadata, the compiled library, caller-side features, input copies and outputs are additional. A 256-position two-query trace returns 98,304 bytes. Statistics return eight bytes per input ID. The four evidence outputs use 20 bytes per requested position, at most 1,920 bytes. The read adds no persistent allocation or second transcript.

## Generated checks

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s sketch_index/tests -v
python -B -m sketch_index.bench
```

The tests include lexical parity under unrelated context codes, independent scalar and batch parity, all 64 bit flips, repeated words and addresses, a natural lexical collision and eviction, suffix edits, invalid inputs, independent storage and capacity checks. The evidence comparison covers arbitrary committed addresses, every bit flip, overlap, cap and mismatch boundaries, sentinel handling, stale output mutations and rejected future addresses. A two-target check shows why a read after a trace can leak the current token through both suffix matches and counts. The longest exercised stream has 16,384 positions.

The smoke benchmark measures nine fresh 16,128-position prefills and 256-position two-query traces on generated IDs and codes. It checks each trace against scalar queries before reporting median CPU and wall times. Construction is timed separately. Compilation, projection of hidden states, model execution, ranking and task scoring are excluded. The fixture digest is SHA-256 over the first addresses and then the second addresses in row-major little-endian `int32` format. It measures index consistency. Language quality and performance on longer streams require separate evidence.

The generated address digest reproduced in two local builds with NumPy 1.26.4 was `e9ddc69c21ca4516537ed289a36233d04e41c383d544dd2fadb59a973c2c5964`. Both ordinary and undefined-behavior sanitizer builds passed all 18 generated checks.
