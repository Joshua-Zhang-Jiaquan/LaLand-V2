# Precomputed target offsets for streamed AR rows

This is an opt-in cycle-four experiment. It has no training or dispatch entry point. Use the input adapter and the reader together. The released worker and its optimizer, checkpoints and receipts are unchanged.

The [native segment](../architecture/network.py) computes the target list from the loss weights with `nonzero`. On CUDA that operation needs the result length on the host. Both checkpoint levels can repeat the search. [Bundle.get](../../hl-block200/data.py) already produces a CPU boolean mask for each row. For [AR corruption](../architecture/decoder.py) the nonzero weights are exactly the true positions of that mask if any answers exist, and every position otherwise.

* The adapter delegates to [objective.inputs](../training/objective.py), capturing the same CPU mask from the single call to `get`. Token transfer, the native boolean mask transfer, corruption, loss weights, seeds and the linked flag remain unchanged.
* Ordinary rows allocate one local device range of at most 4,096 int64 values with the standard geometry. Every segment reuses its prefix. Linked rows gather ascending CPU offsets, compute segment boundaries by binary search and transfer a single vector of local indices per row. Each lookup slices this vector by immutable CPU bounds. Duplicates in annotations remain a single selected position, as in the native mask.
* The row checks both tensor version counters before slicing. The native forward passes the weight and index views as checkpoint leaves. No row state lives on the model. A segment with no answers still executes the empty CE chunk, scatter, copy head and original reductions. The index enters only after the hidden states and routing losses are computed.
* Multirow and diffusion inputs follow the original input path. Plain tensor weights still invoke the inherited segment. The opt-in reader factory covers aligned F1, F2, H1 and H2 with the four [stream_c4](../stream_c4/) modes. It retains the original outer checkpoint grouping. The separate [outer bypass](../stream_outer/) has its own class checks and is outside this experiment.

## Local use

Run from `experiments/icml2027` with the research import paths. Only synthetic data are required.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s target_offsets/tests -v
```

For a future single streamed row in an isolated comparison, construct the reader with `target_offsets.model.make(arm, mode, size)` and load the matching weights strictly. Use the native placement, gradient accumulation and synchronization context. The example assumes the caller supplies a precomputed global batch, a single assigned member and an aligned research recipe with no teacher or routing supervision.

```python
import torch
from stream_c4 import row_scope
from target_offsets import inputs
from training.objective import combine

rows, linked, seeds = inputs(bundle, begin, [member], step, device, recipe)
segment, group = recipe.stream.get(str(batch.width), [4096, 16])
with row_scope(net):
    with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False):
        result = net(*rows, segment=segment, group=group, seeds=seeds)
        loss, statistics = combine(result, linked, batch, recipe, world)
    loss.backward()
```

Use the original dense weight as `rows[3].weight` when inspecting the opt-in path. Never pair these structured rows with a native reader. The synthetic tests compare full output tensors, global-denominator objective, statistics, all named FP32 gradients and any vocabulary lease counts byte for byte on tiny CPU BF16 readers. They check grouped replay, empty segments, 13-token CE chunks, uneven tails and prefix isolation. The 524,288-position case checks indexing only. A call counter covers the Python tensor method in the segment, without claiming all device synchronization disappears. CUDA time, host overhead, memory, distributed parity and the effect on training throughput remain unmeasured.

On the single-thread CPU fixture all six paired readers and row choices passed. The 288-position row has five segments in three groups. Each baseline issued five Python `Tensor.nonzero` calls in forward and another seven during replay. The indexed variant issued zero in either phase. The exact number of replay calls depends on checkpoint early stopping and the runtime version.
