# Exact continuation candidates in one 64-bit word per position

## Final 524K replay

The [4 MiB array](verified-11778.json) reproduced the ordered reference results for all **20,480 lookups**. Two independent replays each processed 41,943,040 appends across 40 intact and 40 exchanged histories. The 3,481 nonempty lookups returned 7,700 postings. The [tracking experiment](../copy_path/PRIMARY.md) used 1,850 nonempty lookups on intact histories. The array size excludes its header, input storage, and the neural reader. This comparison checks implementation agreement only.

~~~sh
python -BS -m suffix_packed.panel_check suffix_packed/verified-11778.json \
    --expected 1b0739e74c5601d76434ff4e09c59e5a2b183da4e054536655d3aa5704b2dc16 \
    --tracking copy_path/trained-11778.json \
    --parent 7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b
~~~

## Ordered lookups on the F2 development panel

At step 11,650 the [2 MiB array](verified-11650.json) reproduced all 20,480 lookups after 20,971,520 appends over 40 original and 40 exchanged histories. The two independent runs produced the same aggregate bytes. There were 2,875 nonempty lookups and 6,359 returned postings. The [paired protocol](REPLAY.md) checks posting order and shorter views against the original lookup and a direct scan. It uses the archived [tracking predictions](../copy_path/EXPLORATORY.md). It tests index correctness, without a claim of faster inference or greater accuracy.

~~~sh
python -BS -m suffix_packed.panel_check suffix_packed/verified-11650.json \
    --expected bcf9672f430582d701f254d52085c2ca2ed616731f58a8832d0940ee0ca37be8 \
    --tracking copy_path/trained-11650.json \
    --parent 251c14d472352dc24cb3729bb96efe031544e3ac90147fb5cf36de7308306ffe
~~~

**Both implementations need 4 MiB of arrays at 524,288 tokens.** They returned the same IDs, order, offsets and lengths as the existing [14 MiB native index](../suffix_native/README.md) in the measured streams. Use eager removal as the compact reference for future experiments. The [CPU trials](TABLES.md) show a memory tradeoff. Neither candidate met its own criterion for lower online CPU time. Existing training, scoring and serving entry points are unchanged.

| At 524,288 on the doubled stream | First variant | Follow-up |
|---|---:|---:|
| Median process CPU ratio to separately timed reference | 1.090 | 0.964 |
| Pairs with a lower CPU time | 0/8 | 7/8 |
| Visits on the forced single-bucket miss | 7 | 524,284 |

During both comparisons the hot loop included a lookup, its output fingerprint and the next append. Even the slower first variant took a median 46.9 ms of process CPU time for 524,288 such operations. Model execution and Python calls are excluded. Changing the implementation has no intended effect on the learned distribution or on how many distant matches are useful.

## How it works

The horizon H can be any integer from 16 through 524,288. Token IDs must fit in 18 bits, which includes the prepared Qwen vocabulary. A single stream owns an array of H words, with the following fields.

| Bits | Purpose |
|---|---|
| 0–17 | Observed token |
| 18–36 | Distance to an older posting in the same bucket, zero at the end |
| 37–56 | Bucket head, encoded as a ring slot plus one, zero for empty |
| 57–63 | Seven-bit filter on the four-token key |

The token and the bucket head living in a word have different lifetimes. Appending preserves the head even if it just changed at the same address. Before overwriting an ID, clear a head that points to the outgoing key. For an older link, sum **distances** from the current position. Stop before dereferencing any record whose complete four-token key is outside the current crop. Expired positions form a tail in that order. Their old contents can never regain eligibility after wraparound.

The [eager index](index.hpp) passes over the bucket before inserting a successor. If it encounters four previous occurrences of the same key, it unlinks the fourth and retains any intervening postings of other keys. An evicted posting cannot return to the newest four because four newer occurrences will expire later. Each read verifies the full four-ID key and extends the match leftward up to sixteen IDs. The tag has no authority over equality. Uniform bucketing gives expected constant work at fixed load, while collisions can require linear work.

The [delayed build](delayed.py) removes exactly one call from the frozen source. It performs constant work per append. An exact lookup still stops at the fourth match. A miss in a bucket containing a very frequent unrelated key can become expensive. See the [collision experiment](DELAYED.md). The native timing and this collision count use separate binaries.

## Use from Python

Compile only in a private local directory with a trusted compiler. Use one stream at a time per index. Keep the library and context open for the entire stream. The same object must never be called or closed concurrently. Batch extension commits chunks of at most 4,096 tokens. Validate the entire input first if atomicity across multiple chunks is needed.

```python
from tempfile import TemporaryDirectory
from suffix_packed import Index, Library, binding

with TemporaryDirectory() as private:
    lib = Library(binding(private))
    with Index(524288, library=lib) as index:
        index.extend([1, 2, 3, 4, 7, 1, 2, 3, 4])
        assert index.lookup() == ((4, 7, 4),)
        assert index.storage_bytes == 4194328
        index.append(8)
```

## Reproduce

Run from `experiments/icml2027` on 64-bit Linux. The registered controls use g++ 13.3.0, a single pinned CPU core and Python's standard library. Reproducing the delayed study requires the same native compiler, CPU model, niceness and access to the recorded core. Raw wall clocks vary. Use fresh outputs outside the source tree. An unsuccessful timing run has no admissible result.

```bash
python -BS -m unittest discover -s suffix_packed/tests -v
python -BS -m suffix_packed.delayed --bounds
python -BS -m suffix_packed.table | cmp - suffix_packed/TABLES.md
nice -n 15 python -BS -m suffix_packed.bench > "$FIRST"
nice -n 15 python -BS -m suffix_packed.delayed > "$SECOND"
```

The [first design](DESIGN.md) predates both implementations. The [follow-up](DELAYED.md) was fixed after inspecting the first timing contrast. Independent direct scans cover overlapping and wrapped keys, extreme IDs, head aliasing, equal tags, forced collisions and partial batch failure. The bounds check also uses undefined-behavior and bounds sanitizers. Public trial records contain aggregate counts, fingerprints and clocks only.
