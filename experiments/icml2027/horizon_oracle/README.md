# Independent prefix likelihood check

`from horizon_oracle import reference` provides `reference(rows, observed, base)`. It returns a contiguous NumPy float64 array of per-token negative log likelihoods with shape (7, 256). The order is local, buffer, full, equal, global, conditional and final.

Supply three histories in that order, with one lookup row for each of the final 256 targets. Positions index visible successors relative to histories of 4,096, 266,240 and 524,288 tokens respectively. Each row contains up to four distinct positions in descending order with their token IDs and match lengths from 4 through 16. For a restricted third view, rebase positions into full coordinates. Observed IDs are in 0 through 248,069. Neural losses are finite nonnegative nats. The caller verifies the actual lookup, historical content, nested views and neural predictions.

The scorer derives weights from exclusive prefix sums of losses, with a common offset removed before summing. NumPy long double intermediates reduce rounding error where supported. No model or index is loaded. Only the generated tests import the earlier suffix cache to compare the three child predictions.

## Bounds for every prefix

Write P for the product of neural probabilities of the realized targets. For child j, write Qⱼ for the product of fixed sparse predictions, using the neural prediction unchanged on abstention. The uniform online mixture has product Cⱼ = (P + Qⱼ)/2, at least P/2.

On any partition of a prefix, the product of uniform posterior blends reset independently per group is

    ∏ groups g [(C₁g + C₂g + C₃g) / 3] ≥ (C₁ C₂ C₃)^(1/3) ≥ P/2.

Here Cⱼg multiplies the original child predictions at the indices in group g. The child state continues across all bins. The first inequality applies the arithmetic–geometric mean inequality within each group. The partitions are singletons for equal, one group for global and full-match bins for conditional. The final posterior takes the arithmetic mean of the global and conditional products. It therefore also retains at least P/2, limiting cumulative excess loss against neural to log(2). Retaining only the global contribution would give log(4).

For nested views a missing full posting implies shared abstention. The three other bins have longest full match 4–7, 8–15 or 16. With k active bins encountered so far, conditional retains at least 3⁻ᵏ of any child product, global at least 1/3. Their final mixture retains at least (1/3 + 3⁻ᵏ)/2 ≥ 5/27. Excess loss against each child is therefore at most log(27/5). The scorer also accepts independent synthetic views. The sharper child bound requires the shared abstention condition. Neither bound guarantees improvement on any individual target.

From the experiment directory run

```sh
ulimit -v 225000
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s horizon_oracle/tests -v
```
