# Shared F2 weights for serial CPU serving

[Design](DESIGN.md) fixes the comparison. Use one evaluated cycle-four F2 loaded into ordinary, contiguous, versioned FP32 CPU tensors **outside** inference mode. The pool reuses the [replica builder](../prepared_inference/replica.py) and [F2 checks](../prepared_incremental/__init__.py). Each request constructs an original [F2](../dual_greedy/f2.py) with fresh state. The predictor, native pointer and 32-slot AR decoder stay unchanged. There are no installed counting hooks.

## Usage

Here `prompt` has 16,128 visible text IDs, `accepted` is the common sequence of 256 arrivals, and `library` is an independently verified joint postings library. The session sees each arrival only after prediction.

```python
import torch
from frozen_reader import prepared
from dual_greedy import Projection
from joint_reader import Session

with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    with prepared(net) as pool:
        storage = pool.layout
        native = {}
        for size in (3840, 16128):
            steps = []
            with pool.reader() as r:
                r.prefill(prompt[-size:])
                for y in accepted:
                    p = Projection(r.emit(), r.vocab, (), 0.)
                    steps.append((p.greedy("base"), p.scores(y).base))
                    r.append(y)
            native[size] = steps
        steps = []
        with pool.reader() as r, Session(
            r, prompt, library=library, neural_start=len(prompt) - 3840,
            controls=False, targets=len(accepted)
        ) as session:
            for y in accepted:
                session.predict()
                steps.append(session.accept(y))
        assert native[3840] == [(s.choices.native, s.scores.native) for s in steps]
```

Use `controls=True` for the adaptive control too. The same pool also supplies a reader to `adaptive_greedy.Session`. Existing entry points accepting a model keep their own construction. Pass the leased reader at the point where a fresh `F2(net)` would otherwise be created.

Use one CPU thread and one active request at a time. Neither the source nor its replica may be modified while the pool is open. The reader exposes only immutable capacity metadata under `r.net.cfg.max_seq`. Do not access private attributes, install hooks or write through aliases. Version and structure checks at request boundaries detect ordinary mutation and rebinding. They cannot guarantee detection of external writes, changes via `.data`, class patches or transient mutations. Discard all outputs on any failed check. The reader expires on leaving its context. An optional `r.carry()` audit clones the committed archive and can be expensive.

## Accounting and controls

`frozen_reader.account("200m", n)` is a static estimate for `n` native emissions with autocast caching disabled. The pool checks the actual tensor inventory against the geometry.

| 200M F2 | Bytes |
|---|---:|
| Original FP32 weights | 802,773,132 |
| Additional replica including retained FP32 copies | 401,567,110 |
| Total resident weight tensors | 1,204,340,242 |
| BF16 cast outputs at setup, included in replica | 401,206,022 |
| Recurrent native BF16 weight cast outputs per emission | 397,146,950 |
| Of which tied text slice | 127,011,840 |

The recurrent subtotal counts the body, two uses of the embedding projection, text output and pointer query, gate, shift and reliability. It excludes prefill, address construction, clean commits and activation conversions. The table is stored once per model. Input embedding rows feed the BF16 projection directly. The output uses the same table's text slice. Linear weights and biases also convert once. Normalization, gamma, time embedding, slots, pointer offsets, free gates and other tensors retain FP32 storage. All nonlinearities, alignment features and reductions keep their original implementation.

These bytes describe tensor storage or explicit cast outputs. They do not measure DRAM traffic, peak RSS, workspace, index size or elapsed time. Audit explicit conversions in a separate pass with `pool.casts()` around a whole request. The dispatch counter returns weight and other output values plus table call count. Use `prepared_inference.audit.Casts(net)` separately for native or setup counts. Require parity against each branch's own unprepared execution before timing. Charge preparation once, include both reader boundary checks and session cleanup in each request, report how many requests share preparation and record final release separately. No trained parity, speed or accuracy result is claimed.

## Generated checks

Run from `experiments/icml2027` with the project dependencies installed.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s frozen_reader/tests -v
```

The tiny tests use 256 and 512 visible IDs, an in-memory postings oracle and a nonzero aligned head. The accounting tests alone require only the standard library. Run them with `python -BS -m unittest discover -s frozen_reader/tests -p test_account.py -v`.
