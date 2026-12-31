# Cycle-four execution accounting

Run from `experiments/icml2027` with Python 3.11+ and the private round-four results directory.

```sh
python -BS -m unittest discover -s stream_accounting/tests
python -BS -m stream_accounting "$ROOT"
```

For F1, F2, H1 and H2 at seed 42, compare packed update 2 (16,384 × 32) with streamed update 8,836 (65,536 × 16). Each global batch already spans eight ranks. Divide by 524,288 and 1,048,576 physical positions respectively. The ratio divides long by short. Phase differences subtract short from long after normalization.

The verifier matches each credited training row with its step metadata and uninstrumented replay. It checks both replay receipts against the later metadata, the execution file digest, all eight replay summaries, rank matrix totals and the seven operator fields. For this fixed model each rank sampled 11,523 values. We require all reported absolute discrepancies to fall within the trainer's absolute tolerance of 0.00001. Summaries cannot reconstruct relative checks. The tool reads no weights and cannot verify checkpoint bytes.

[Dispatch accounting](../training/execution.py) counts two matrix FLOPs per multiply-accumulate. ATen counts include views and exclude profiler, collective and modeled optimizer entries. These calls differ from kernel launches. Unsupported floating outputs remain a coverage warning. Grad-enabled backward includes checkpoint recomputation. Other replay work can remain in ordinary backward.

Only the clean [replay](../training/train.py) supplies throughput. The traced copy measures operations and distorts wall time. Its timing ratio reports that overhead separately. Both samples occur in warmup, with width, global batch and execution mode changing together. The phase differences describe work and cannot establish time attribution. Use [qualification](../training/qualification.py) for steady rates and the scheduler ledger for billed hours.

## Observed warmup replay

[Verified aggregate](cycle-four.json) for the four active cycle-four readers. Ratios compare the 65,536 run against the 16,384 run per physical position. Measured operation counts come from the instrumented replay. Time comes from the matching clean replay.

| Reader | Matrix FLOPs ratio | ATen calls ratio | Time ratio |
|---|---:|---:|---:|
| F1 | 1.360 | 21.021 | 4.856 |
| F2 | 1.358 | 21.086 | 4.763 |
| H1 | 1.362 | 20.781 | 4.952 |
| H2 | 1.360 | 20.848 | 4.948 |

Across arms the increase in matrix work with gradients enabled during backward was 482–484 million FLOPs per position. The much larger call count motivates checking how often the program replays layers and dispatches short operations. The [isolated CPU experiment](../stream_c4/README.md) measures two ways to reduce this work. These ratios do not predict their GPU speedup.
