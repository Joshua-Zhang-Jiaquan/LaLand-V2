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
