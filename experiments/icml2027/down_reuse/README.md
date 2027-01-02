# Tiny CPU experiment for saved down projections

This is the [down-only retention proposal](../decoder_retention/README.md) on the four-layer, 256-position D2 CPU mirror. It has no device entry, data reader or training registration.

## Using the engine

Construct one `down_reuse.Engine(net)` on an idle tiny D2 CPU candidate in ordinary gradient mode after loading its weights. Use one CPU thread, disabled autocast caching and a separate row lease per serial row. Supply exactly four 64-position cuts from the same row.

```python
from down_reuse import Engine
import torch

engine = Engine(net)
with engine.row() as lease, torch.no_grad():
    output = [engine.initial(lease, i, *cuts[i]) for i in range(4)]
    gradients = {}
    for i in (1, 3, 0, 2):
        gradients[i] = engine.backward(lease, i, *cuts[i], upstream[i])
```

Each cut contains the shifted FP32 hidden input, the rotary pair, and the bank of state, BF16 keys, BF16 values and causal layout used by [decoder replay](../decoder_replay). Calls return fresh detached tensors. The first call returns hidden and scalar attention mass. The derivative returns gradients for the four differentiable inputs followed by all 29 decoder masters in original order. Give the derivative its reconstructed cut and actual FP32 upstream gradient. The order above tests index lookup only. Leave the training autograd order unchanged.

## Scope and checks

The private [refresh mirror](../decoder_refresh) still reads shared FP32 masters through detached parameter objects. It refreshes the BF16 projection weights once per row. On the first visit each down projection runs the original bias-free linear operator and saves its BF16 output. Before a derivative the caller restores that cut to one fixed staging block. The reconstructed forward uses the staged values. Its backward computes the original two flattened BF16 matrix products for the input and weight derivatives. Each use converts its own weight derivative to FP32 on the existing cast edge. No derivative flows into the saved values.

A row accepts chronological initial cuts followed by one derivative per cut in any order. The engine checks the row token, cut ID, weight versions, buffer bindings, versions and visit counts. For this CPU audit it also clones initial cut inputs, hidden states and masses to check their byte equality at reconstruction. Those extra copies are outside the proposed [device storage calculation](../decoder_retention/TABLES.md). The tiny retained down outputs occupy 64 KiB and staging occupies 16 KiB. Slot storage is private to the engine and is overwritten before each new derivative phase. Only a successfully closed row is valid. Discard the engine on failure and create a fresh one after a serialized restart. Untracked storage writes, higher derivatives, threaded calls and sharing a lease are unsupported.

## Generated checks

Run from `experiments/icml2027` in the project environment.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s down_reuse/tests -v
```

[The tests](tests/test_down.py) compare strided cotangents, original two-mask attention, the refreshed decoder, saved-tensor isolation, product counts, versions and error paths. A test-only private binding connects the actual caller's cut IDs to the engine during generated streamed objective, clipping, AdamW and restart checks. It changes no module globals. This package does not establish CUDA arithmetic, graph capture safety, DDP parity, memory feasibility or speed.
