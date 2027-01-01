# Reuse lexical choices during predictive student replay

This optional experiment removes the second lexical search from a checkpointed
`state_device` segment. It keeps each original 4,096-position cut, the student's
group reductions and the existing CE head. Tiny CPU mirrors use their original
64-position cuts. There is no trainer registration or launch path.

## Use

Take the exact tensors, linked indicator and seed list from one
`state_device.Candidate.inputs` call. Enter inside the existing synchronization
policy for this row. Both contexts take the unwrapped student. Call the module
normally so the input identity check runs. In a future distributed test the
outer call would go through the original DDP wrapper.

```python
import state_device
import state_route

with state_device.row_scope(net) as head, state_route.row_scope(net, rows[0]) as routes:
    with torch.autocast(net._candidate.device.type, dtype=torch.bfloat16, cache_enabled=False):
        out = net(*rows, seeds=seeds, teacher=target,
                  segment=net._candidate.segment, group=net._candidate.group)
        loss, stats = objective.combine(out, linked, batch, cfg, world)
    loss.backward()
```

Use fresh scopes for the next row, even when the source values repeat. The
adapter requires exclusive use of one student, the candidate device's normal
stream, immutable inputs and parameters, one forward and one full first-order
backward. Optimizer writes belong outside both scopes. Inference, alternate
checkpoint policies, activation offload, retained graphs, concurrent forwards,
custom input hooks and writes through untracked storage aliases are outside
this experiment. A failed scope releases its own references and hook. It does
not roll back gradients. Discard a failed update.

## What is reused

The original forward still calls [lexical.lookup](../architecture/lexical.py)
with the same clean pages and absolute offsets. Each block queries the preceding
page and can select only older pages. The selector has no query into teacher
targets or model parameters. With lexical retrieval, supervision disabled and
no diagnostics, [routing.select](../architecture/routing.py) consumes the
first 16 ranks, then takes the same first two for the sparse read. The adapter
copies those 16 ranks into signed int16 after checking the null sentinel and
prefix bounds. Page IDs fit because the maximum archive has 32,768 pages.

On replay the adapter widens that cut to int64 and returns the genuine original
posting tensor for the carry. This retains the existing prefix checks. It
recomputes the student, aligned pointer, teacher loss, decoder and CE normally.
The method binding is private to the scoped instance. It keeps the two cycle
wrappers' bytecode and redirects their zero-argument `super().prepare` calls
through private copies to the original network method with a local lexical
dependency. There are no changes to module globals. The call chain depends on
the reviewed Python implementations and needs rechecking if either wrapper
changes.

The guard checks the source tensor's identity, storage geometry and version,
each segment's IDs, positions and previous posting identity, and the versions
of both saved tensors. It checks the master and device lease on every use and
all registered parameter and buffer identities at entry, before forward, at
first replay and at completion. It requires one reuse for every original cut.
CUDA value guards use the existing asynchronous assertions. Any future
qualification must synchronize and reject asynchronous errors.

## Structural counts for one row

Each skipped 4,096-position search avoids sorting 7,936 page events and
reranking 128 queries with 62 candidate slots each. The table assumes the
direct group path and one checkpoint replay per segment.

| Positions | Searches skipped | Event entries skipped | Shortlist payload | Referenced postings |
|---:|---:|---:|---:|---:|
| 131,072 | 32 | 253,952 | 128 KiB | 192 MiB |
| 262,144 | 64 | 507,904 | 256 KiB | 384 MiB |
| 524,288 | 128 | 1,015,808 | 512 KiB | 768 MiB |

`routes.forward` counts native searches and `routes.replay` counts reuses.
`routes.bytes` counts new shortlist storage at one byte per position.
`routes.posting_refs_bytes` sums the original 6 MiB table references at
forward completion. Earlier results already serve as the next segment's
checkpoint inputs. For example, the flat 524,288-position path has 127 such
inputs. This cache also holds the final posting and releases each reference
on reuse. The totals describe logical payload. They exclude allocation
rounding, parsing and guard work, the replay cast, gradient storage and all
other model memory. They establish neither peak memory nor a speedup. A
future hardware comparison must measure complete paired updates, check
numerical and restart parity on every rank and account for the new guards.

## Generated checks

From `experiments/icml2027` in the study environment run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s state_route/tests -v
```

The tests compare two tiny serial updates with an in-memory restart across
all four predictive students, including sparse and ordinary rows, losses,
accumulated gradients, clipping and AdamW. They count event sorts separately
from adapter counters. A selector-only check uses two 4,096-position cuts,
changes future clean IDs, and compares all 16 ranks to the contiguous
[reference](../route_replay/plan.py). The tests also cover narrowing overflow,
wrong rows, aliases, stale tensors, missing backward and cleanup. They do not
exercise a production-sized student, distributed collectives or H100 timing.

Seven generated CPU tests passed on January 1. The earlier incomplete
attempts stopped for shared host memory pressure and supplied no results.
The final run covered P1, P2, D1 and D2. A separate same-device
comparison is still required to quantify latency and high-water memory.
