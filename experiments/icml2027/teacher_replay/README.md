# Frozen D2 teacher continuation replay

Six generated CPU tests passed. They verified the matching staged path, position and carry refresh, two-row independence, subsequent writes after simulated graph replay and rejection of changed weights or precision. These checks do not exercise CUDA capture. [The prior integrated D2 run](../graph_device/TABLES.md) used the original teacher.

This is an isolated prospective comparison for one adjusted, frozen FP32
pilot teacher on each H100 at 131,072 positions. No training code imports the
prototype. It changes teacher execution only. No measurement is included.

## Compare in order

Use one CPU thread, an exclusive worker and the strict D2 CUDA policy on its
selected default stream. Set up each session outside update timing and charge
its setup, warmups, persistent allocation and teardown separately. Use generated
rows. Check the existing cast-only control first, then the staged eager
control, then the captured version.

```python
import architecture
import teacher_cast
import torch
from teacher_replay import Session

def extract(fn, teacher, ids):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, cache_enabled=False):
        return fn(teacher, ids)

def check(candidate, expected):
    assert candidate.dtype == expected.dtype == torch.bfloat16
    assert torch.equal(candidate.view(torch.uint8), expected.view(torch.uint8))

# Two different, versioned, contiguous int64 rows each shaped [1, 131072].
refs = [extract(architecture.extract_teacher, teacher, ids) for ids in rows]
for ids, ref in zip(rows, refs, strict=True):
    check(extract(teacher_cast.extract_teacher, teacher, ids), ref)
for capture in (False, True):
    with Session(teacher, capture=capture) as session:
        results = [extract(session, teacher, ids) for ids in rows]
        for got, ref in zip(results, refs, strict=True):
            check(got, ref)
        assert session.counts() == dict(rows=2, first=2, continuations=62,
                                        replays=62 if capture else 0)
```

The example retains both outputs deliberately to catch aliasing. Keep it out of
timed or peak-memory comparisons. Each session initially prepares the 80
projection tensors using [teacher_cast](../teacher_cast). Both staged variants
refresh their contents from FP32 masters once per row, even on the first row.
The captured variant additionally runs three synthetic continuation warmups and
captures one continuation on a private stream. Every replay runs on the
selected default stream. The eager variant isolates changes to storage, copy
traffic and offset representation from graph dispatch.

## Reset and ownership

Each row starts with an eager 4,096-position cut and no prior history. This
preserves the 128-entry cumulative sum in [Layer.forward](../../hl-block200/model.py).
The next 31 cuts each prepend the immediately preceding FP32 carry to the
128 block states. A length-one int64 device tensor broadcasts the refreshed
absolute offset into **both** rotary positions and adjusted background counts.
The [original encoder](../architecture/network.py) consumes all input carries
before overwriting their storage. Each hidden target is copied into a fresh,
ordinary BF16 output before the next call reuses the graph output. No student
sees the private buffers.

The session holds 187.5 MiB of BF16 projections, 1,331,200 bytes of FP32
carry, 32 KiB of input IDs and eight offset bytes. CUDA capture also retains
the 5 MiB continuation output and a graph pool. A complete returned target
is 160 MiB. These are tensor payloads. They exclude temporary carry values,
master weights, allocator slack and graph workspaces. Capture leaves encoder
matrix work unchanged and staging adds copies. The two serial rows still pay
160 projection refreshes plus two eager first cuts and 62 continuations.

The worker must exclusively own the teacher and its streams. Keep the model,
precision settings and input stable throughout each call. The session checks
master identities, versions, addresses and private staging addresses at row
boundaries. Never modify storage through untracked aliases, override module
methods, or use the same session after a restore. A failed call invalidates
the session. Close it and rebuild. Treat asynchronous CUDA errors as fatal.
Buffers retain their last contents until overwritten or released. Close waits
on the selected default stream and drops the session's graph and tensor references.

## Generated checks

Run from `experiments/icml2027` with the usual training dependencies.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s teacher_replay/tests -v
```

Tiny CPU mirrors allow two to four complete cuts and explicitly enable BF16.
Ordinary CPU training uses FP32 for the teacher. The tests cover original
and cast-only references, changed future IDs, independent rows, reused output
storage, interruption, precision and mutation. Actual CUDA capture, scan
determinism, target parity at full width, restart, peak memory and integrated
update timing all require a separate device check before adoption.
