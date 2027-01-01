# Private D2 decoder replay

`Engine(net)` binds the already placed training student from [state_device](../state_device). The caller keeps the student alive. Construct before the first update, outside any row, in ordinary grad mode without autocast. Use one thread and the default stream on the current indexed H100 under [strict D2 settings](../stable_device/settings.py), or a tiny CPU mirror. Only full 4,096-position segments of 131,072-position rows and full 64-position segments of 256-position CPU rows are supported.

```python
from decoder_replay import Engine

engine = Engine(net)
masters = engine.parameters
engine.check()
with torch.no_grad():
    hidden, mass = engine.initial(x, rot, bank)
    dx, dstate, dkeys, dvalues, *gradients = engine.backward(x, rot, bank, dy)
engine.check()
```

The caller owns both autograd edges and all checkpoint decisions. Call `check()` outside autocast with gradients enabled on entry to and exit from each row. The check verifies precision, parameter objects and storage addresses once at each boundary. Never swap storage or update weights inside a row. Rebuild after parameter replacement. In-place optimizer steps and in-place value restoration between rows leave the mirror connected.

Supply shifted FP32 hidden states, a pair of rotary tensors and `(state, keys, values, layout)` using the [shared layout](../decoder_layout/model.py). The explicit FP32 upstream gradient has the hidden shape. Both calls accept uncached BF16 autocast and strided inputs. Keep them outside inference mode with gradients disabled. Every invocation refreshes all its inputs, including replay after intervening calls. The output and four input derivatives are followed in the example by gradients in the exact order of the original body parameters and then the final norm. All returns have independent storage and are detached. Mass carries no gradient.

Only decoder module structure is copied. Each new leaf shares exactly one original FP32 master storage without inheriting its parameter hooks. The engine never sets the original gradients or registers student hooks. The [two capture graphs](../decoder_unit/DESIGN.md) run separately on CUDA. Only the CPU mirror temporarily enables internal autograd and shields its private derivative from surrounding saved-tensor hooks. Concurrent callers and higher derivatives are unsupported.

From `experiments/icml2027` use the existing environment for the tiny synthetic CPU checks.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s decoder_replay/tests -v
```

These checks cover the decoder boundary. Integrating the cut requires separate verification of shared bank gradient accumulation, replay lifetimes, synchronized updates, restart, memory and throughput.
