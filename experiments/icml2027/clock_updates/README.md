# D2 clock and seed reuse preflight

This is an opt-in comparison on generated seed-42 updates at 131,072 positions.
It earns zero training credit. The two arms share the [combined
session](../reuse_session/README.md) with decoder weight refresh and, on
CUDA, captured frozen teacher continuation. The reference `n` executes
that unchanged path. The candidate `c` adds [row_clock.reuse](../row_clock/README.md)
inside each existing serial row and its backward. Every clock projection and
Gaussian draw uses its original arithmetic, gradient path and absolute offsets.
Only two FP32 sine/cosine pairs and one int64 seed persist across visits within
a row, a 24-byte payload excluding allocator and Python overhead.

## Integration

Use the existing strict admission, fresh student and teacher, workspace,
policy, process group, memory limits, independent inspector and release checks.
Pin `clock_updates/{__init__,counts}.py`, `row_clock/__init__.py` and the
[reuse_updates](../reuse_updates/README.md) dependency chain. Pin the arm
definitions as well. The report schema cannot identify the treatment.

* `clock_updates.witnessed(device, emit)` returns the unchanged
  `(report, parts)` and all six events. Each arm audits teacher outputs
  independently at 10,883 and 10,884, then restores update one and repeats
  10,884. Preserve failed numerical records. An allocation failure still
  reaches the existing memory-limit handler.
* Require five exact comparisons, including both restarts, full state and
  local gradients. Compare the reference to the prior combined candidate
  on matched inputs. Only after external same-release authentication pass
  the verified arithmetic core to `clock_updates.run(device, emit, arithmetic=core)`.
  This times one new candidate on all 120 updates with the original
  20 warmups, event sampling on 9–16 and independent first-two-update checks.
  Duplicate teacher auditing stays off during timing. Compare complete
  verified trials at identical width and precision.

The adapter binds a private capture subclass for the candidate. The original
row context still owns DDP scope, input checks and gradient observations.
The clock context and its guards are inside the update timer. After the
existing final RNG and session checks, ranks exchange only private integer
coverage records outside the timing interval. Accept a report only after
these checks succeed. Events alone do not establish completion.

## Work checks per rank and update

Each update uses two serial rows. The table counts active vocabulary table
derivatives and empty CE calls per pass. Empty replays are checked separately.

| Geometry | Two ordinary rows | One ordinary and one linked | Candidate clock calls per pass | Gaussian calls across both passes | Clock and seed builds |
|---|---:|---:|---:|---:|---:|
| 8 ranks, 32 segments per row | 1,024 active, 0 empty | 513 active, 31 empty | 128 | 128 | 4 and 2 |
| 2 ranks, 4 segments per row | 8 active, 0 empty | 5 active, 3 empty | 16 | 16 | 4 and 2 |

Both arms check vocabulary witness differences against the rotating rank
assignment. The candidate also checks each serial slot's forward, replay,
projected positions, cast and master-gradient counts. The uninstrumented
reference implies 384 host-value constructors at full width. The candidate
requires six. This difference does not measure blocking copies, latency
savings or throughput. Additional Python and device guards may cost time.

## CPU reproduction

Run from `experiments/icml2027` with the pinned generated-device CPU dependencies.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -BS -m unittest discover -s clock_updates/tests -v
python -BS -m unittest discover -s row_clock/tests -p test_source.py -v
python -BS -m clock_updates.smoke --timing
```

The first two commands use the standard library. The final command starts
two single-thread loopback Gloo workers and requires Torch. It checks the
existing full CPU fingerprint and two fresh candidate timing-prefix
updates, including emitted records. Omit `--timing` for the numerical
witness alone. The CPU mirror uses 256 positions and FP32 teacher targets.
It cannot establish CUDA graph parity or predict device speed.

Two independent CPU runs with different Python hash seeds produced an
identical [receipt](cpu.json). Both matched the earlier six observations
and the two-update prefix check. The comparison earns zero training credit.
