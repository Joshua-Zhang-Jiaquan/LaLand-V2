# Full-step decoder replay evidence

[Measured effect](../graph_device/TABLES.md) · [Cross-run projection](../graph_device/matches.json)

The [arithmetic](../graph_device/arithmetic.json) and [timing](../graph_device/timing.json) projections reproduce the comparison. Numerical and timing trials were independent allocations.

Run from `experiments/icml2027` with a single CPU thread. The [registration](../graph_device/DESIGN.md)
maps both new paths to the earlier strict candidate. The report compares complete generated
updates. Component timings and six-update diagnostics cannot supply a sustained speedup.

Use the canonical `{"receipt": ..., "summary": ...}` envelopes returned by the
[registered reducers](../graph_device/bundle.py), including the launcher duration for
timing. Supply independent SHA-256 file pins for each input. All JSON files use
sorted keys, compact separators and one final newline. [The reader](__init__.py)
pins the earlier [arithmetic](../stable_device/arithmetic.json) and [timing](../stable_device/timing.json)
envelopes. The archived summaries omit the full state and per-update traces.

```sh
ulimit -v 130000
python -BS -m unittest discover -s graph_effect/tests -v
python -BS -m graph_effect --arithmetic graph_device/arithmetic.json --sha256 "$ARITHMETIC_SHA"
python -BS -m graph_effect --arithmetic graph_device/arithmetic.json --sha256 "$ARITHMETIC_SHA" \
  --timing graph_device/timing.json --timing-sha256 "$TIMING_SHA" \
  --matches graph_device/matches.json --matches-sha256 "$MATCHES_SHA"
```

## Optional cross-run checks

For an independent reviewer with separately authenticated full reports in memory,
[project](project.py) reruns the strict validators and compares the original records.
Use the SHA-256 of each corresponding canonical report file, distinct from the
envelope pins. The prior strict arithmetic report pin is fixed by the registration.

```python
from graph_effect.project import project
from stable_device.entry import canonical

proof = project(stable, graph, stable_timing=stable_timing, graph_timing=graph_timing,
                pins=dict(stable=old_a_pin, graph=new_a_pin,
                          stable_timing=old_t_pin, graph_timing=new_t_pin))
public_bytes = canonical(proof) + b"\n"
```

Omit both timing arguments and both timing pins for arithmetic only. Retain the
original reports privately. Only the digest and agreement projection belongs in
`matches.json`. The projection binds to canonical worker summaries, before the
envelope reader adds launcher duration. It compares full initialization and six
update records, all 120 timing input commitments and metric records, and the
three available post-clip states at updates 1, 2 and 120. State includes the
optimizer group binding, weights and buffers, clipped gradients and AdamW moments.

Without a projection, comparisons rely on the caller's authenticated envelopes
and explicitly flag missing checks. Replaying receipts and authenticating the
two distinct releases remain separate responsibilities. A negative arithmetic
result or invalid timing prefix blocks a speedup claim. Historical drift or
later trajectory disagreement also precludes an equivalent-work comparison.
The report grants no training credit and deals only with generated D2 at 131K.
