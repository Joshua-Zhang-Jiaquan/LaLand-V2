# Correcting a streaming ridge inverse

[Study design and bound](DESIGN.md) · [Single reader](solve.py) · [Direct checks](reference.py) · [Paired report](report.py)

The exact solver scales a prefix Gram matrix by its current length.
A fixed initial regularizer instead allows us to update one inverse
with a rank-one write. I1 uses one additional read of that matrix
to correct for the change in length. The write is identical to I0.

```python
from ridge_inverse import reference, solve

paths = {m: solve.trace(x, words, ptr, ids, m, diagnose=True)
         for m in ("I0", "I1")}
checks = reference.verify(x, words, ptr, ids, paths)
```

The two inputs describing the sequence are FP64 normalized keys
`x` of shape (16,384, 64) and accepted int32 `words`. The int32
row pointer `ptr` has 257 entries. It indexes a flat int32 array
`ids` of proposed words. Use `diagnose=False` for one path during
inference. The function returns only its three-column signal matrix
in this mode. Candidate generation and the scoring head are unchanged
from the [fixed-head comparison](../ridge_binding/README.md).

From `experiments/icml2027`, run the generated checks with

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest --import-mode=importlib -q -p no:cacheprovider ridge_inverse/tests
```

The generated checks include zero keys, a sharp error-bound example,
causal writes, separate direct solves and independent whole-history
resampling. They provide no measured language or timing advantage.
