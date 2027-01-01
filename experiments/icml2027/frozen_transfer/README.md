# Frozen neural transfer arrays

The [registered design](DESIGN.md) covers only generated CPU observations.
The fit witness and all new arrays remain private. This command replays the
original 192-update toy P2 once. It never fits a head. The next stage must
independently reproduce and freeze the original whitening maps and heads.

From `experiments/icml2027`, use the original P2 witness as `FIT` and a
fresh absolute directory `NEW` under an existing private parent.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s frozen_transfer/tests -v
python -B -m frozen_transfer.capture --source "$FIT" --out "$NEW" \
    --sha256 0acc0cd1cf34889f40eebfc0f6b2df784bb34a27bb6b392b44fa47d75a951049
```

Keep the printed manifest SHA-256 independently after readback. The caller
authenticates the code and the digest. Do not derive this pin from the
directory being verified. The loader uses NumPy and the original pure
function binding utility with the same import path. It needs no Torch.

```python
from frozen_transfer import NAMESPACES, VIEWS, load

data = load(root, expected)
raw = data["raw"].reshape(2, 12, 5, 4, 4, 2, 16, 16)
pooled = data["pooled"].reshape(2, 12, 5, 4, 4, 2, 16)
labels = data["labels"].reshape(2, 12, 5, 4, 4)
```

The first five axes are namespace, layout, view, query and canonical
queried bits. The two features are immutable FP32 arrays in native page
order. Only the features enter a readout. Keep the unsigned byte labels
separate for scoring. Add 90 to map equality labels to vocabulary IDs.
`data["bits"]` has shape (1920, 2) in native page order.

The loader checks an independent manifest, each exact file digest, fixed
NPY headers, private permissions and aggregate controls. The two sets
of features share each observed forward. The original and restored
predictions, memory mask, current and future mutation, and reversed
execution remain separate calls. Reusing histories across changed
queries could mask a reader bug. The code keeps all five passes for
each quartet and adds a direct prefix scan with no neural computation.
