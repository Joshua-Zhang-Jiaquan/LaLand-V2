# Is the checkpoint usable, and what work does it represent?

[Linked payloads and clocks](TABLES.md) · [Protocol](DESIGN.md) · [Independent decision replay](../gate_margins/README.md)

Each row links a checkpoint to its preceding save, verified sidecars and
accepted update log. The check reads all model bytes without loading a
model. A missing pinned file fails the audit. Earlier intermediate payloads
can rotate and have a [separate observation record](../restart_audit/CONTINUATION.md).

The first 65K profile illustrates the importance of the sampling time.
F1 reports 90.39% GPU busy at update ends and 47.98% across 841 periodic
snapshots. Both figures describe the same 120-update interval. The
periodic measurement excludes the update with development. The full
interval includes warmup. The [phase analysis](../activity_phase/README.md)
restricts the sample to matched updates after warmup and weights updates
equally. GPU busy alone cannot measure useful arithmetic throughput.

Each interval ends at a scheduled profile or stage boundary. The optimizer
column multiplies the sum of update durations by eight cards and divides
by 3,600. The trainer clock includes additional work. The 8,954 to 10,882
interval spans an interruption. Its accepted updates include some work
that is excluded from the round minimum. Only a reconciled closure and
the separate credit review can establish eligible hours. No field here
reports the scheduler invoice.

## Checks

The first commands verify the public chain, calculator and presentation.
The private command additionally requires the authenticated training store,
the named checkpoint and its payload digest observed independently.
It can run while later stages are in progress.

```sh
python -BS -m unittest discover -s boundary_snapshot/tests
python -BS -m boundary_snapshot.report | cmp - boundary_snapshot/TABLES.md
python -BS -m boundary_snapshot --root "$ROUND_FOUR" \
  --arm "$ARM" --step "$STEP" --expected "$CHECKPOINT_SHA256" \
  | cmp - "boundary_snapshot/evidence/$ARM-$STEP.json"
```

Do not infer a promotion from one of these files. The separate auditor
recomputes the decision, including the extra 131K probe where applicable.
An execution profile has no promotion score. A hold keeps the affected
reader at its verified endpoint.
