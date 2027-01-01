# Quadratic comparison of two historical pages

A tiny P2 CPU experiment. The native lookup remains causal and unchanged.
The residual receives the two selected historical value pages and their
validity bits. It has no access to addresses, token IDs, slot positions,
targets, quartet membership, query representations or fitted statistics.
The learned map tests whether ordinary training can use second moments.
The grouped covariance fit in [value_geometry](../value_geometry/DESIGN.md)
and the ungrouped fit in [value_plain](../value_plain/DESIGN.md) used
different preprocessing and supervision.

## Interface

```python
from quadratic_read.layer import build, switch

net, base_signature = build("P2", "distance")
with switch(net, "additive"):
    pass  # Run the same forward pass with the trained weights.
```

Build each of `native`, `additive` and `distance` separately. Augmented
models share initial weights. Use the [original generated prediction
path](../equality_probe/run.py) with direct copy disabled, no checkpointing
and CPU FP32. Save the mode separately from the state dict. Use
`switch(net, "off")` on an augmented model to omit its residual.
The switch restores the mode even on exceptions.

`net.pair(values, valid)` accepts the original bank tensors at indices 2 and 3
with shapes `[B,S,2,48,8]` and `[B,S,48]`. It skips the 16 recent slots.
An incomplete pair is masked before normalization and after feature formation,
giving exactly zero residual and zero input gradient for that block.
The `[B,S,1,32]` residual broadcasts to all 32 final hidden slots before
the existing tied vocabulary readout.

## Formula and scale

Normalize every 16-channel slot x by its RMS with epsilon 1e−6.
For each page form the mean of the 16 outer products xxᵀ and subtract I.
Pack the 136 upper-triangle entries with off-diagonals multiplied by √2,
preserving the Frobenius norm. Sort each coordinate's 16 summands before
averaging for a canonical FP32 reduction. Each summand receives the same
mean gradient even at ties. Apply one shared bias-free 136→16 linear map
to the two pages to obtain a and b.

* **Distance** uses (68/5)(a − b)² coordinatewise.
* **Additive** uses (68/5)(a² + b²), removing the cross term.

Append the mean of those 16 features as a scalar distance or its additive
control. This redundant coordinate supplies a shared direction for learning.
The bias-free 17→32 output map starts at zero. The initial prediction matches
native P2 and only the output map receives an initial gradient in this branch.

For a scale reference, assume independent isotropic normalized slots of
squared norm 16 and ignore epsilon. The expected squared norm of the centered
page mean is (16² − 16)/16 = 15. Each default linear weight has variance
1/(3 × 136). Under independent pages both unscaled comparisons have mean
2 × 15/(3 × 136) = 5/68 per coordinate. The reciprocal targets unit mean
at initialization. Learned and correlated values can have different scales.

Both branches add 2,720 weights and 4,896 linear multiply-accumulates per
block. Additional work includes 32 slot normalizations, 4,352 coordinate
products, 272 length-16 sorts and reductions, the comparison and broadcast.
Additive uses 32 squares and distance uses 16. No extra search or prefix
state is needed. Fixed geometry gives no latency or quality guarantee.

## Generated checks

From `experiments/icml2027` with the existing CPU dependencies available

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s quadratic_read/tests -v
```
