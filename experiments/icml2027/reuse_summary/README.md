# Reproduce the generated component decision

[Measurements](TABLES.md) · [Aggregate](result.json) · [Run report](../reuse_device/README.md)

[Decision rule](../reuse_device/DESIGN.md) · [Frozen teacher](../encoder_unit/DESIGN.md) · [Decoder projections](../refresh_unit/DESIGN.md)

The caller supplies authenticated GPU records in local rank order, even ranks 0, 2, 4, 6 first and odd ranks 1, 3, 5, 7 second. The collector must separately verify the worker release, eight distinct physical H100s with matching capacity and software, allocation and clocks. This package rechecks each source validator, cross-card teacher agreement, timing layout, reported phase durations and the 94.7% allocator cap. It cannot authenticate a launch or give training credit.

```python
from hashlib import sha256
from reuse_summary import aggregate, canonical, render, verify

public = aggregate(even, odd)
verify(public)
data = canonical(public) + b"\n"
pin = sha256(data).hexdigest()
text = render(public)
```

`public["decision"]` selects a teacher path and a decoder path. Its `integration_candidate` flag means at least one changed. A new integrated study would need its own review. No rate is derived from these components.

## What the public evidence preserves

Each study retains four anonymous cards sorted by canonical content. Each card contributes four windows. Both the teacher's two-row extraction window and the decoder's one-row forward and reverse window include ownership of results. For each path the record retains the synchronized wall duration, the CUDA event span and allocator peaks. Wall times recover the original integer nanoseconds from the workers' milliseconds with a round-trip check. Rows 0 and 1 are generated input labels. The public record omits worker identifiers, model and token payloads, generated target fingerprints, private storage locations and timestamps.

`comparisons` divides total reference time by total candidate time for each card, both pooled relative orders and all windows. Within a teacher window the reference or candidate can run first relative to one another even when a third path precedes both. The decision requires strictly smaller total candidate wall time on **all four cards and both pooled orders**. Paired wins, ties and losses count windows. Events and staged-eager diagnostics never determine the choice.

The captured teacher must beat native and also beat cast-only whenever cast-only beats native. Otherwise keep cast-only if it beats native, or keep native. The decoder retains graph replay unless refresh beats it. The original eager decoder and the full training update remain unmeasured. Setup, warmups and numerical checks stay separate from measured windows. Decoder verification has allocator peaks only. The table leaves its missing time explicit.

`verify` checks the schedules and arithmetic from the public measurements. It cannot recover private correctness evidence from timing numbers. The caller binds the public bytes to the reviewed originals and supplies the file digest independently.

## Offline commands

From `experiments/icml2027` run

```sh
ulimit -v 130000
python -BS -m unittest discover -s reuse_summary/tests -v
python -BS -m reuse_summary summary.json --sha256 "$PIN"
```

The input is exactly sorted compact JSON followed by one newline, with the digest over all file bytes. The command writes Markdown to standard output. Tests use generated receipts only.
