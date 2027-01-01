# Sustained D2 decoder replay

Use `replay_rate.run(device, emit, arithmetic=verified)` only after the integrated
replay diagnostic passes on the same strict release. The caller owns process
setup, numerical admission and separate identification of this trial. The
report retains the original `sustained-step-v1` schema and `state_device` mode.

A private binding of [execute](../sustained_step/engine.py) makes one replay
session after the fresh build. Its setup contributes to the cumulative clock.
Each original update runs inside that session, including the original section
samples, memory checks and events. The adapter verifies two rows and 64 initial,
64 reused and 64 backward visits per rank per update (eight each on CPU).
Checks surround the update, outside its inner timer. Events can precede the
exit checks. Accept only a successful final report. Generated timing provides
zero training credit.

## Checks

From `experiments/icml2027`, run the standard-library tests with
`python -BS -m unittest discover -s replay_rate/tests -v`.

After integrating `replay_row`, the following optional Linux CPU smoke check
compares two fresh updates against the existing two-rank Gloo witness. It checks
the inputs, losses, clipped gradients, weights, moments, RNG and event stream.
This leaves CUDA replay and sustained performance untested.

```bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' GLOO_SOCKET_IFNAME=lo
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B - <<'PY'
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

def smoke():
    import torch
    from generated_step.driver import CPU
    from replay_rate import _run
    from sustained_step.rehearse import _mirror
    ref = _mirror(False, False)
    rng = torch.get_rng_state()
    events = []
    obs = _run(CPU, events.append, _limit=2)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(ref[k] == obs[k] for k in ("initial", "settings"))
    assert len(obs["updates"]) == 2
    for a, b in zip(ref["updates"], obs["updates"]):
        assert all(a[k] == b[k] for k in ("step", "data", "metrics", "state"))
    assert events == ([] if torch.distributed.get_rank() else
                      [dict(event="update", **u) for u in obs["updates"]])
    return {"passed": True}

def worker(rank, store):
    from confirmation_training.binding import bind
    from generated_step import driver
    result = SimpleNamespace(value=b"")
    bind(driver._rank, run=smoke)(rank, store, result)
    assert bool(result.value) == (rank == 0)

with TemporaryDirectory() as tmp, get_context("fork").Pool(2) as pool:
    store = (Path(tmp).resolve() / "gloo").as_uri()
    pool.starmap_async(worker, [(0, store), (1, store)]).get(timeout=360)
print("Two CPU updates matched.")
PY
```
