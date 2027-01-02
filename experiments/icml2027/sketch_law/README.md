# Bounded correction of listed token probabilities

The caller supplies a causal candidate list and already scaled features.
A row represents one next-token forecast. The model learns one coefficient
per feature. Include a column of ones for an intercept if desired.
All coefficients receive the same penalty.

## Probability law

For each listed ID i use native log probability lᵢ and feature row Xᵢ.
Let S be the sum of exp(lᵢ) over the unique listed IDs, a = 1 / max(1, S)
and r = max(0, 1 − S). The correction and group probabilities are

```text
δᵢ        = 12 tanh((Xᵢ θ) / 12)
Z         = r + a Σ exp(lᵢ + δᵢ)
qᵢ        = a exp(lᵢ + δᵢ) / Z
q_other   = r / Z
```

Every unlisted ID keeps its original weight before division by Z.
Their relative probabilities are unchanged. An empty row has Z = 1.
The implementation rejects S above 1 + 2⁻¹⁹. Smaller excess can arise
from FP32 score storage. In this case the listed mass is rescaled to one
and residual mass is zero. Each forecast reports the removed mass
`adjustment = max(S − 1, 0)` and the applied factor `scale = a`.
Listed and residual probabilities must sum to one within 10⁻¹².

## Inputs and use

```python
from sketch_law import Batch, predict, objective, fit

training = Batch(ptr, words, logp, X)
result = fit(training, labels, target, l2, maxiter=200, ftol=1e-12, gtol=1e-8)
if not result.success:
    raise RuntimeError(result.message)
theta = result.x
value, gradient = objective(theta, training, labels, target, l2)

view = Batch(eval_ptr, eval_words, eval_logp, eval_X,
             top=top, high=high, residual_top=residual_top, residual_high=residual_high)
forecast = predict(view, theta)
score = forecast.observe(eval_labels, eval_target)
```

| Name | NumPy shape and dtype | Meaning |
|---|---|---|
| `ptr` | N+1 int32 | Nondecreasing offsets from zero to M |
| `words` | M int32 | Distinct nonnegative IDs within each row |
| `logp` | M float64 | Finite native log probabilities including any native pointer |
| `X` | M × F float32 | Caller-supplied features, one row per listed ID |
| `theta` | F float64 | Coefficients |
| `top`, `residual_top` | N int32 | Native top ID and strongest unlisted ID |
| `high`, `residual_high` | N float64 | Exact native log probabilities for these two IDs |
| `labels`, `target` | N int32, N float64 | Accepted IDs and exact native log probabilities |

Retain the input arrays unchanged for the lifetime of the batch. Supply
all four ranking fields together or omit them. For greedy scoring the
native winner must be listed with its exact FP64 score. Supply the
lowest ID among tied best unlisted tokens. A reserved native candidate
is suitable only if every higher-ranked native token is listed. When
the residual mass is zero the unlisted ID and log probability may be
−1 and −∞. Greedy comparisons use recorded scores, with exact adjusted
ties resolved by lowest ID. FP32 rounding can change a near tie.
Without ranking metadata, `pred` and `hit` are both `None`.

`predict` receives no outcomes. Its read-only `listed` and `delta`
vectors follow the M listed entries. The remaining fields `residual`,
`logz`, `scale`, `adjustment` and optional `pred` follow the N positions.
The caller can consume these values before accepting the next token.
A batched evaluation assumes the caller excluded future evidence from
every feature row, including any feedback built from earlier steps.

`observe` returns N per-position values for `nll`, `clipped` and,
if available, `pred` and `hit`. A listed target's recorded score must
equal the exact native score or its FP32 rounding. The NLL uses the
exact native target log probability, adding log Z and subtracting
δᵢ + log a for a listed ID. The normalizer and forecast stay unchanged.
An unlisted target requires positive residual support. Its native mass,
plus that of a different known residual winner, must fit the residual
within the absolute 2⁻¹⁹ rounding tolerance. Negative losses within
2⁻¹⁹ of zero are clamped and flagged. Larger violations raise an error.

## Fitting and convergence

`fit` uses a single zero initialization and SciPy L-BFGS-B with the
provided iteration and stopping limits. It returns the full
`OptimizeResult`. Check `success`, `status`, `message`, `nit`,
`fun` and the infinity norm of `jac` before using its coefficients.
An iteration limit can produce a finite vector without convergence.
The smooth cap makes this a local optimization problem.

The objective averages loss over all N positions, including empty rows,
then adds λ‖θ‖² / 2. Each listed row contributes

```text
(qᵢ − 1[i = accepted]) (1 − (δᵢ / 12)²) Xᵢ / N
```

to the gradient, plus one penalty term λθ for the full objective.
A clamped position contributes zero data gradient. The feature matrix
stays in FP32. Bounded row blocks are cast to FP64 for the forward
and gradient products. Sums, probabilities, losses and coefficients
use FP64. Storage scales with listed entries and positions plus the
input features. No position-by-vocabulary matrix is needed.

## Generated checks

From `experiments/icml2027` run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s sketch_law/tests -v
```

The tests cover dense full-vocabulary predictions and gradients,
finite differences, optimizer status, future-feature changes, empty
rows, saturated corrections, a residual winner, ties, FP32 rounding,
invalid inputs and reductions spanning multiple feature blocks.
