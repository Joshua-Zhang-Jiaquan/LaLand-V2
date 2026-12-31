# A reusable BF16 replica for F2 decoding

The original `prepared_inference` front end accepts the base architecture only. Here its existing storage builder and precision checks prepare the actual cycle-four F2 class. Each new request uses either `read_time_131.Session` or `read_incremental.Session` unchanged. The historical `dual_greedy.f2.F2` still checks the model class, residual reader, aligned head and configuration. The predictor, 131K lexical index, queries, posterior odds and clean commits run in the chosen session.

## Use

Load an ordinary versioned FP32 CPU F2 outside inference mode and put it in eval mode. Keep the source fixed. Use the historical 130,816-ID prefix and A–D keys.

```python
import torch
from prepared_incremental import prepared

with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    with prepared(net) as reader:
        layout = reader.layout
        session = reader.session(prefix_ids, "D", incremental=True)
        pre = session.queries
        rows = list(session.teacher_forced(observed_ids))
        more = list(session.generate(8))
        calls, work = session.queries, session.meter
```

Use `incremental=False` for the original full-block decoder. The 256-decision budget covers both iterators. Start a fresh session for an independent stream. Sessions on the same thread may share a prepared reader and interleave steps. Each request has a separate prefix, KV state, odds, index and counters.

- `queries` gives cumulative actual `reader` and `query` calls from hooks on the replica. Take a copy after prefill and subtract to isolate decoding. `meter` follows the incremental schema. For the original path the work counts follow the native 32-row schedule. Inspect `count`, `neural_position`, `lexical_position`, `pending` and `odds` before closing the context.
- For a separate numerical audit, supply `observer=fn` to `reader.session`. Each prediction calls `fn(position, emission, postings)` once, before acceptance. The observer gets an independent logits copy and immutable pointer, gate and visible posting data. The session also records actual QKV input positions by layer in `body_work`. Without an observer these copies and hooks are absent. `session.carry()` optionally clones the whole committed archive and can be expensive.
- In a separate untimed pass, wrap execution in `with reader.casts() as counts`. This reuses `prepared_inference.audit.Casts` for explicit FP32 to BF16 outputs from both `aten.to.dtype` and `aten._to_copy.default`. Weight and other counts are numbers of output values. Table counts are calls. Use `Casts(net)` separately around preparation and around the unprepared control. These counts do not measure memory traffic, backend packing or latency.

## Scope and evidence

Each linear parameter and the full tied table get one BF16 storage. The remaining values stay FP32. The input table feeds an autocast projection, and output logits reuse the transposed projection and text slice of the same table. `reader.layout` reports source and additional tensor storage. Both remain resident. Include preparation and release in cold timings and state the number of requests sharing setup in warm timings. Scratch, archive, observer arrays and Python overhead require additional memory.

The reader checks inference mode, autocast, thread, module membership, parameter identity, version, storage pointer and gradient flags. Changes invalidate all sessions. Closing the context releases the internal replica, including when iterators survive. Concurrent modifications, external storage writes, direct private access, global hooks and monkeypatched methods are unsupported. Use unmodified contiguous model storage with identity ties. No model or training method is part of the public interface.

Tiny generated tests exercise strict meta-model intake with `assign=True`, a 512-ID prefix, neural windows of 256 and 512, 32 forced then 32 greedy slots, and one or two queries. Each prepared path is compared with its own original, including raw logits, pointer terms, postings, choices, losses and committed state. On this CPU the D fixture converted 2,751,136 parameter values with 64 table casts in either original. Preparation converted 51,739 values with one table cast and kept 7,104 FP32 values. It added 131,894 bytes to the 235,372-byte source. Neither prepared execution recorded a further parameter cast. Activation conversions remained. Trained-model parity, hardware speed and total memory use need separate measurement.

Under the dispatch probe on this PyTorch build, a synthetic 128-ID neural prefix hit a `CausalBias` subclass error in the original short cached attention path. The registered windows and the 256/512 tests use banded attention for cached appends. Keep dispatch instrumentation separate from timings.

Run from `experiments/icml2027` with project dependencies installed.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s prepared_incremental/tests -v
python -B -m prepared_incremental.tests.test_prepared
```
