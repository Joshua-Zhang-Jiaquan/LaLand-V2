# A compiled CPU read of the 160-byte archive

[Qualification](../rate_archive/README.md) · [Paired clock design](DESIGN.md) · [Native loop](kernel.cpp) · [Wrapper](engine.py)

**The original clock stopped at its numerical check.** The [incident
report](INCIDENT.md) records two independent diagnostic replays and a
separate timing protocol. The first clock cannot justify a larger study.

Parallelize the additions across independent query rows. For a given
query and event, keep the original order of all 160 additions, with
FP64 accumulation followed by division by 640 and conversion to FP32.
The projection and lookup tables are shared with the original routine.
A 256-event tile reuses its partial sums across four successive bytes.

For N events and Q queries, there are 160 N Q additions and
2 ceil(Q / 32) native calls. With 12,288 events and 32 active queries,
the sums require 3 MiB. The original and transposed tables for one block
can coexist at 5 MiB each. This excludes the 960 KiB of base tables, query
projections, output, any contiguous input copy and other runtime storage.
The operation still visits every earlier event.

## Descriptive cost on one CPU thread

[Timing table](TABLES.md) · [Aggregate](clock.json) · [Failed comparison](INCIDENT.md)

The diagnostic clock started again at the first of eight histories.
It reproduced the original cross-shape discrepancy, preserved the
unpadded dense operation and verified all 1,296 measured returns
byte for byte within shape. Two reductions from these same clocks
gave identical results. The independent reduction used rational
arithmetic on integer durations and differed from the floating-point
summaries by at most 2.85 × 10⁻¹⁴ in milliseconds or ratios.

For a single query the median paired CPU ratio of compiled to Python
was **0.525**. For 258 queries it was **0.222**. Against warm dense Q
the ratios were **1.974** and **4.966**. All eight histories showed
the same direction for both shapes. The compiled method retains
the [smaller keys](../rate_archive/BUDGET.md). That storage reduction
did not translate to a CPU saving against the warm dense score
operation in this sample. Leave the larger reader clock closed.

These are diagnostics on a shared host, using one CPU thread and
the software versions in the aggregate. No claim about end-to-end
latency, accelerator performance or extrapolation to longer archives
follows from the ratios.

## Reproduction

Use the [earlier CPU environment](../rate_archive/README.md#reproduction)
and a Linux host with a C++17-capable g++. Compilation is local to the
running CPU. The wrapper checks the source pins, disables floating
point reassociation and contraction, and deletes the temporary build
directory after loading the shared library.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider \
  rate_kernel/tests rate_archive/tests
```

Use `rate_kernel.eligible()` to verify the aggregate first. The full
measurement requires the original M book, packed earlier codes, earlier
keys, queries and Q scores for the eight registered histories. Replay
the frozen source checks and compare the exact key hashes against the
parent records. Pass the verified arrays to `measure.observe` inside one
`with Engine() as engine` context. Keep the ordered records private.
Use `stats.summarize` and `stats.render` to release only the aggregate.
The generated tests contain no history data and establish no speed gain.
