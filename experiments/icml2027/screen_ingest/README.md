# Verify a shared Relay9 checkpoint

[Paired estimates](../matched_screen/README.md) · [Curves](../screen_figure/README.md) · [First four-way report](../../../results/icml2027/cycle-four/relay9-1024/README.md)

Point the ingest tool at an authorized copy of the private run tree. Its `src` directory contains the pinned release manifest, configurations, panel and frequent IDs. The four `relay9-*` directories contain append-only metrics and GPU samples. This tool reads local files only. It creates a fresh output directory after all four streams pass the checks.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m screen_ingest.release "$SOURCE" 1024 "$FIRST"
python -B -m screen_ingest.release "$SOURCE" 1024 "$SECOND"
for file in TABLES.md summary.json trajectory.csv
do
  cmp "$FIRST/$file" "$SECOND/$file"
done
```

Choose a common positive multiple of 256. The reader checks the ordered updates, step-zero model, matched development rows, recorded decisions, manifest, normalized loss checks and agreement with the aggregate metrics. It permits an unfinished line at the end of a live stream. Development statistics include every measurement through the selected step. The interval and sign conventions are in [matched_screen](../matched_screen/README.md).

The cost window ends before the selected development check. It starts 128 updates earlier. Each device contributes equally to the utilization and memory means. Coverage and minimum device means help identify stalls. Kernel activity can include communication and occupied memory includes reservations. A high occupied fraction does not measure useful arithmetic. Reported positions include repetitions of ordinary training packets.

Only derived aggregate files belong in the results tree. The checks can detect incompatible runs and malformed records. The aggregate files alone cannot authenticate the original weights, replace a per-document replay or establish generalization beyond the familiar panel. To exercise the parser on generated data run `python -B -m pytest -q -p no:cacheprovider screen_ingest/tests` from this package's parent directory.
