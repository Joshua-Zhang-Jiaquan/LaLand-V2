# Measuring a short neural reader with a 262K continuation index

[Design](DESIGN.md) · [Language comparison](../short_reader_262/DESIGN.md) · [Earlier attention-matched timing](../aligned_span/DESIGN.md)

This opt-in benchmark compares 3,840 and 261,888 neural prompt positions with one identical 261,888-token continuation prefix. Both paths use two evidence queries per block. It times 64 forced decisions in two blocks. The 256-token scoring panel used for likelihood is outside the benchmark.

## Generated checks

From `experiments/icml2027` use the repository training dependencies. Both test commands work without training artifacts. The first uses only the standard library. The second also covers the generated 262K index and tiny CPU F2 sessions at reduced neural lengths.

```bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -BS -m unittest discover -s short_time_262/tests -p test_replay.py -v
python -B -m unittest discover -s short_time_262/tests -v
```

## Authenticated measurement

Run only after the repository includes the verified F2 step 11,650 public boundary. The operator supplies the private round-four root, checkpoint payload SHA-256, boundary file SHA-256, and terminal decision chain SHA-256 independently. The [existing eligibility routine](../short_reader_262/neural.py) replays all five reader decisions and validates the primary 262K development report and separate 131K probe. It authenticates archived reports without opening any input corpus. Only generated token IDs enter the reader.

Use the [historical reader environment](../historical_reader/README.md) and an idle CPU core. Choose a fresh path for `RESULT`. Progress goes to stderr. A failed or interrupted run has no admissible report.

```bash
umask 077
python -B -c 'from historical_reader import launch; import sys; launch(["-m","short_time_262.run",*sys.argv[1:]])' \
  --root "$ROUND_FOUR" --checkpoint "$CHECKPOINT_SHA256" \
  --boundary "$BOUNDARY_SHA256" --chain "$CHAIN" > "$RESULT"
sha256sum "$RESULT"
```

Keep the witnessed report digest separately. Offline replay requires that digest, the published boundary and the same source checkout. It reconstructs all intervals, orders and paired summaries and checks the audit commitments. Rechecking live gate decisions or regenerating numerical traces requires a fresh authenticated run.

```bash
python -BS -m short_time_262.verify "$RESULT" --sha256 "$REPORT_SHA256" \
  --checkpoint "$CHECKPOINT_SHA256" --boundary "$BOUNDARY_SHA256" --chain "$CHAIN"
```

## Reading the report

- `report.cpu.short_savings_pct.total` is the primary measure. Each percentage uses S and L from the same pair. Positive values favor the shorter neural prompt. `long_over_short` reports L/S. Both clocks retain all four paired values including regressions.
- Durations are integer nanoseconds. `prefill_only` starts after setup. `prefill` includes setup. `through_first` includes both and the first decision. `decode` covers 64 decisions. `total` also includes release. The two warmups remain in `trials` for verification.
- The native reader uses FP32 parameter storage and uncached BF16 autocast. The timed reader preconverts weights inside setup and uses the incremental projection and fixed attention implementation. Before timing, both variants must agree at each length on clean and repeated requests. Separate neural lengths may legitimately choose different predictions.
- `layout` counts source and additional replica tensor storage. `scratch` records the incremental decoder's local KV allocation per block. `storage` records three untimed snapshots at prefill and after each commit. `carry_storage_bytes` counts underlying tensor storages once, including the neural page index and archived K/V and IDs. Those subset fields overlap the total. `container_bytes` covers the separate continuation index object, ring, dictionary and tuples, excluding Python integers. None of these is peak memory. Dense audit arrays, carry copies, tensor temporaries, allocator overhead and prompt objects also require headroom.

The verifier cannot derive predictions from hashes alone. One generated repeat and four paired orders on one CPU host do not establish quality or a transferable speedup.

## F2 at step 11,650

[Four timed pairs](TABLES.md) · [Verified measurements](trained-11650.json)

Keeping the full continuation index and shortening only the neural prompt saved **58.95%** of total process CPU time at the median, ranging from 58.50% to 61.72%. Through the first prediction the saving was 85.43%. The remaining 63 forced predictions took about six CPU seconds in both paths. The main benefit was the shorter prefill. Consequently the percentage saved on longer completions may be lower.

We used one thread pinned to logical CPU 34 on a shared host. The corresponding median wall-time saving was 61.01%, with more variation. The retained neural state after prefill decreased from 143,722,240 to 9,520,896 bytes. Each path also kept the same separate continuation index. These are storage snapshots and exclude temporary allocations. The 64 forced decisions use one generated request. A serving comparison on H100 remains open.
