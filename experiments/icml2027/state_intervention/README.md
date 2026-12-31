# Does cell two use the updated state?

This opt-in inference diagnostic compares three paths through one frozen
[P1, P2, D1 or D2](../state_loop/README.md) checkpoint. It measures causal
next-token predictions. No teacher, labels or clean future tokens enter the
latent transition.

Let `v(z, θ)` be the shared cell with the same fixed condition throughout.
Write `δ = π/(2N)`. P starts at zero and uses `a = 1`, `b = 1/N`.
D starts at the same stateless Gaussian draw for each path and uses
`a = cos δ`, `b = −sin δ`. All paths execute the first update
`z₁ = a z₀ + b v(z₀, π/2)`. For two steps the following table gives the
state before the final normalization and projection.

| Mode | Second cell input | Direct path | Final state |
|---|---|---|---|
| `reset` | z₀ | a z₀ | a z₀ + b v(z₀, δ) |
| `skip_only` | z₀ | a z₁ | a z₁ + b v(z₀, δ) |
| `native` | z₁ | a z₁ | a z₁ + b v(z₁, δ) |

Reset uses the existing `no_feedback` switch. It computes the first velocity
and then discards the entire first update. Skip-only supplies the initial
state to the second invocation of the tied cell while preserving the original
skip arithmetic. Its temporary module views have private child registries.
They share parameters, install no hooks and never modify the source reader.
Each mode performs the same number of reads, cell calls and decoder passes.
The wrapper adds diagnostic overhead. Measure serving latency separately.

For P2 the skip difference is half of the first velocity. For D2 the difference
is `a((a−1) z₀ + b v(z₀, π/2))`, which includes a change in the initial noise
coefficient. In D2 both controls present the original noise to a cell expecting
a partially denoised state. A penalty can reflect this distribution shift.
P1 and D1 have no second call. Both interventions must be exactly null.

## Scoring

~~~python
from state_intervention import score_suffix, decompose

scores = score_suffix(model.eval(), ids, suffix=256, seeds=42)
effects = decompose(scores)
~~~

Each entry has shape `[batch, suffix]`. Use aligned text with at least one
complete 32-token block before the suffix. The shared prefill and original
autoregressive decoder follow the development scorer. `prepare` also exposes
the ordinary five outputs for selected logits or one-block read-only probes.
The sparse pages, linear bank, copy addresses and pointer bias must agree
exactly. Hidden-dependent pointer queries and copy probabilities can change
downstream. Repeat with `copy=False` for the vocabulary-only sensitivity.

| Signed effect | Per-token NLL difference | Positive values favor |
|---|---|---|
| feedback | skip_only − native | Feeding the update to cell two |
| skip | reset − skip_only | Keeping the direct state path with the cell input reset |
| total | reset − native | Keeping both paths |

The first two differences sum to the third in this order. Nonlinear decoding
can make the decomposition order-dependent. Small logit changes can leave
FP32 target losses tied. Preserve ties and check logits as well as NLL.

## Proposed measurement

Freeze checkpoint hashes, matched training positions, development suffixes,
context widths, row seeds and precision before scoring. Use the 232-document
balanced state-loop development panel first. Report the mean paired feedback
effect at 16K for P2 and D2 separately, with a 95% percentile interval from
10,000 whole-document resamples within the four domains at seed 42. Retain
the same draws across all paths. Report total and skip effects, first-slot
and later-slot loss, 4K crop sensitivity and pointer-disabled contrasts.
Check the one-step null, query and page equality and unchanged native replay
before interpretation. Keep long-range and evidence-exchange probes separate.

These tests estimate dependence on a path within one set of weights. Compare
independently trained one-step checkpoints at matched positions and measured
cost to assess whether the extra call pays for itself. No training outcome,
long-context benefit or hardware speedup follows from the synthetic checks.
