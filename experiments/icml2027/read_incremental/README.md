# Incremental F2 with the 131K lexical index

This optional CPU reader keeps the existing query count, two neural windows and full sparse index from `read_time_131.Session`. Keys A/B retain the last 65,280 IDs, C/D retain all 130,816, and A/C use one query while B/D use two. The lexical overlay sees the entire visible prefix in every condition. Use a fresh request for each independent stream and hold weights, eval mode, precision and inference mode fixed.

```python
import torch
from read_incremental import Session

with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    request = Session(net, prefix_ids, "D")
    scored = list(request.teacher_forced(observed_ids))
    generated = list(request.generate(8))
    work = dict(request.meter)
```

Both iterators share the same 256-decision budget and prior odds. Only an accepted ID changes visible history. For an independent generation comparison start a fresh request. Use the session iterators for acceptance, since appending directly to the base reader bypasses the index, posterior update and scratch release.

## What changes

Native prefill, preparation, pointer terms, vocabulary projection, suffix search, posterior rule and clean commit remain in their original code. A request-local `QueryView` computes the causal body with `architecture.decoder.causal_layer`. At each layer the exact set gains earlier shifted slots with their original rotary positions. The linear state and background count stay fixed. Only the current hidden row is valid. The native alignment, gate and pointer retain their 32-row layout and F2 selects the current row. On accepting slot 31, F2 commits the clean block, then the view drops its KV buffers. Neither model methods nor other requests change.

For 64 decisions starting at a block boundary, layer hooks count 64 body positions per decoder layer, down from 2,048. The candidate still evaluates 2,048 pointer rows, projects 64 vocabulary rows and commits twice. Key/value scratch holds selected history plus at most 31 local positions per layer. `block_kv_bytes` and `block_kv_peak_bytes` count the actual allocated scratch tensor payload only. They exclude the archive, live history, attention temporaries, masks, allocator overhead, weights and index. Prefill lengths and `queries_per_block` are settings. Use `read_time_131.run.meter(net)` for independent counts of actual refiner and query calls. The position savings alone give no latency or total memory estimate.

## Generated CPU checks

Run from `experiments/icml2027` with project dependencies installed.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s read_incremental/tests -v
python -B -m read_incremental.tests.test_session
```

The second command reports maximum absolute differences against native scoring on every slot of two forced blocks per key. The fixture uses a generated tiny F2 with nonconstant alignment weights, a 256-ID prefix and neural windows of 128 and 256. A separate generated check uses all 130,816 lexical IDs while shortening the neural window. The tests also cover greedy replay, partial prefixes, causality, exact carry after both commits, hook counts, precision changes and exhaustion.

On the development CPU the BF16 autocast run had zero observed differences in raw logits, pointer log probabilities, gate log terms, four losses, prior odds and greedy choices. FP32 maximum absolute errors were below 9.54e-7 for pointer logs and 9.41e-8 for losses, with no greedy changes. Forced clean states matched exactly in both modes. These generated checks offer no trained-model equality guarantee. Shape-dependent matrix kernels and reductions can round differently, and small differences can change greedy ties, subsequent inputs and odds. Measure trained equality and timing separately.
