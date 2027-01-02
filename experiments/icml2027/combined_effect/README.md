# Complete D2 updates with teacher capture and decoder refresh

[Registration](../combined_device/DESIGN.md) · [Earlier decoder replay](../graph_device/TABLES.md)

Use the two immutable graph reports and their corresponding combined reports.
Arithmetic and timing are separate allocations. The caller authenticates the
release, source, event files, receipts and eligibility with the
[registered reducer](../combined_device/bundle.py) before projection. Keep raw
reports private. This offline package has no launcher.

## Aggregate the checks

Pass canonical worker report dictionaries and independent SHA-256 file pins
to the projector. The prior graph report pins are fixed by the
[arithmetic registration](../combined_device/entry.py) and
[previous comparison](../graph_device/matches.json). Omit both timing
arguments and their pins for numerical results alone.

```python
from combined_effect.project import project
from stable_device.entry import canonical

proof = project(
    graph, combined, graph_timing=old_t, combined_timing=new_t,
    pins=dict(graph=old_a_pin, combined=new_a_pin,
              graph_timing=old_t_pin, combined_timing=new_t_pin),
)
public_bytes = canonical(proof) + b"\n"
```

Save the aggregate bytes as `matches.json`. The projector reruns the original
strict validators on the four reports. It compares both new arms against the
earlier graph candidate, including each restart and all rank-local gradient
digests. Timing checks cover 120 inputs, 120 metric records and the full
available states at updates 1, 2 and 120. Agreement requires matching precision
flags, configuration, initialization and software. Any missing or failed check
withholds the incremental estimates. The public flags cannot independently
establish equality of the underlying private tensors.

## Verify and render

From `experiments/icml2027`, use the public `{"receipt": ..., "summary": ...}`
envelopes returned by the reducer. Include launcher duration for timing.
All files use sorted compact JSON and one trailing newline. Supply the file
pin for each envelope and the agreement projection. These pins differ from
the raw worker pins. The reader verifies the earlier graph envelopes against
fixed digests. It rechecks the block intervals, signed section savings,
arithmetic comparisons and summary bindings. The worker summary digest
excludes the launcher duration.

```sh
ulimit -v 146000
python -BS -m unittest discover -s combined_effect/tests -v
python -BS -m combined_effect --arithmetic combined_device/arithmetic.json --sha256 "$A_SHA" \
  --timing combined_device/timing.json --timing-sha256 "$T_SHA" \
  --matches combined_device/matches.json --matches-sha256 "$M_SHA"
```

Omit both timing options for an arithmetic-only projection. Without a
projection the renderer reports descriptive measurements alone. The
throughput change uses combined minus graph. Time saved uses graph minus
combined. CUDA sections come from warmup updates 9–16, separate from
updates 21–120 used for throughput. Differences between the two allocations
describe their joint change. They cannot isolate either optimization, infer
262K throughput, grant training credit or establish language quality.
