# Anonymous D2 component totals

**[Measured results](TABLES.md)** · [Aggregate](result.json) · [Cost](../unit_account/TABLES.md)

Decoder replay won all 16 paired windows. Across cards, it reduced the
time for an isolated segment from 265.24 to 88.33 ms. The ratio was 3.003×.
The reusable workspace reduced vocabulary time by about 1.1%. Its forward
pass saved time while its backward pass took longer. All four cards per
comparison favored the candidate on total time.

**Next experiment.** Test the decoder change alone to preserve attribution.
The full reader still needs to prepare the prefix, route to pages, compute
the teacher, run the vocabulary head and synchronize gradients. Decoder
replay moves some work across these boundaries. No projection from the
isolated ratio qualifies another training run.

Reproduce the published aggregate from the experiment directory with

```sh
python -BS -m unit_summary unit_summary/result.json --sha256 46e0b309ae42b939f6661fe7c81c55f486725fced4248f8343c297054acfd628 | cmp - unit_summary/TABLES.md
```

The [decoder](../decoder_unit/DESIGN.md) and
[vocabulary](../vocab_unit/DESIGN.md) studies use separate groups of four
H100s. This package compares paths within each group. It contains no training
or launcher code and requires only the Python standard library.

## Private reduction

The caller must authenticate one complete allocation, its source and strict
policy, all eight distinct devices and their rank assignments. Pass the
original checked decoder dictionaries from ranks 0, 2, 4, 6 and vocabulary
dictionaries from ranks 1, 3, 5, 7 in order. Keep all raw worker records
private. The caller handles the allocation charge separately.

```python
from unit_summary import aggregate, render, verify

public = aggregate(decoder, vocabulary)
verify(public)
markdown = render(public)
```

The reduction requires the original H100 validators. It keeps four anonymous
records per branch sorted by content. There are no identifiers, window
samples, tensors or mappings between branches. The decoder contributes
four paired windows per device. Each window measures four calls per path.
Each order group on one card therefore sums two windows per path. Convert
per-call milliseconds back to window nanoseconds by multiplying by four
and rounding to the nearest nanosecond. The original host counter measures
integer nanoseconds. CUDA event readings have finite precision.

The vocabulary comparison contributes sixteen matched pairs per device.
Each of its two orders sums eight segments per path. It already reports
nanoseconds. Each sum excludes its own warmups. Memory values are maxima
across cards. The vocabulary board estimate combines peak allocator reserve
and any positive device use beyond reserve at the final reading. Decoder
memory uses allocator peaks only. The graph setup clock is separate from
the paired windows.

The `orders` keys name the first path. `all` sums both orders. Divide total
baseline time by total candidate time for each ratio. Wins count pairs with
a shorter candidate wall time. `wall_ratio_range` gives the minimum, median
and maximum of the four device ratios. A branch is green only when its
candidate wins strictly on every device by total wall time and strictly in
each pooled run order. No timing in one branch affects the other.

## Public replay

Serialize the returned dictionary as ordinary finite UTF-8 JSON. Keep its
SHA-256 independently. From `experiments/icml2027` run

```sh
python -BS -m unittest discover -s unit_summary/tests -v
python -BS -m unit_summary "$PUBLIC_JSON" --sha256 "$PIN"
```

Public verification rebuilds all totals, ratios, spreads and signals from
the four-card records. It repeats the vocabulary arithmetic checks and
validates the reduced decoder counts, clocks and peaks. The original decoder
window medians and replay checks require the private records. Anonymous
aggregates cannot prove the identity or independence of the devices.

The signal describes only this generated diagnostic. It confers no approval
and gives no estimate of complete training throughput. Distributed timing,
model-wide numerical equivalence and total costs require separate evidence.
