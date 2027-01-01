# Can a sparse posterior preserve useful distant predictions under a span limit?

We observed a trade-off on the [131K training histories](../mass_floor/TRAINING.md). The uncapped posterior had the best mean log loss of these controls. It exceeded a quarter bit of cumulative excess loss on at least one contiguous span in 16 of 72 intact histories. The [previous rule](../mass_floor/DESIGN.md) stayed within the limit but lost about 0.002 nats per target on average against that posterior. This exploratory decoder experiment asks whether changing the distribution of the sparse weights helps under the same constraint. It leaves the trained reader, runs, evaluation gates and earlier analyses unchanged.

## Prediction

Keep one four-posting lookup and both online suffix predictors. B uses recent matches, F uses all matches. U is the existing uncapped posterior mixture of B and F. Use the original priors and causal evidence updates throughout. All three share the same neural prediction. Each has at most five mixture components, consisting of the neural distribution and point masses at the distinct successor IDs. Merge identical IDs first. Write b and u for the component weights of B and U.

Let C = log(2)/4 nats, s = C initially and v = (1 − exp(−s))/2. Before observing the next token, choose the normalized weights m that minimize KL(u ∥ m) subject to mᵢ ≥ (1 − v)bᵢ. This is a projection in component space. It makes no optimality claim over the vocabulary or over future positions.

The solution is mᵢ = max((1 − v)bᵢ, λuᵢ) with λ chosen so the weights sum to one. For positive uᵢ this follows by setting the derivative of −uᵢ log mᵢ plus a common normalization multiplier to zero where the constraint is slack. Components with zero uᵢ stay at their floor. Start with all components free. Set λ equal to the mass left after fixed floors divided by the free u mass. Fix any violated floors and repeat. Fixing such a component can only reduce λ, so no fixed component must be reconsidered. Each iteration fixes at least one component or terminates. Use log weights and compute available mass as v plus (1 − v) times the free b mass.

After observing y, update s to min(C, s + log(M(y)/B(y))) where M is the projected distribution. Update both child posteriors using that same observed token. At s ≤ 10⁻¹² nats, return B for the remainder of the episode, in both the proposed policy and the matched line control. This numerical guard has no fitted parameter. Count activations. Because M(y) ≥ (1 − v)B(y) ≥ exp(−s)B(y), s remains nonnegative. Summing log(B(y)/M(y)) on any contiguous interval of a single episode gives at most its starting allowance, hence at most C. The proof concerns log loss on a common token history. It does not bound generated sequence error.

## Matched comparisons fixed before the 262K replay

Use only [the scheduled F2 archive](../short_reader_262/DESIGN.md) after the step 11,650 passes and both the original and [component floor](../mass_floor/README.md) replays succeed. Keep all 40 development histories, the two languages, reciprocal pair order, 256 causal targets per history and seed 42. Use the 4K neural base only. B is the 4K index. F uses the complete 262,144 positions, the last 131,328 positions, or the full length with the first 130,816 positions exchanged. All variants use the recorded neural scores, never an additional model run.

The line control chooses the largest fraction of the path from B to U that obeys the same component floors, with its own allowance trajectory. It isolates the value of deviating from a single scalar mixture. Report six NLL differences, positive for lower projected loss on the intact history.

1. Near predictor B minus the projection.
2. Original cap alone minus the projection.
3. Original component floor minus the projection.
4. Matched line control minus the projection.
5. Projection with the shortened index minus intact.
6. Projection with exchanged history minus intact.

Use 10,000 paired bootstrap draws of ten whole pairs per language, independently resampled within each language with NumPy PCG64 seed 42. Use the same draws for all six. Report the centered maximum-absolute-error simultaneous band, pointwise intervals, pair signs, language means and the effect after dropping the three largest positive pairs where present. Require all six lower simultaneous bounds above zero for a joint improvement. Require both distance contrasts to pass for useful evidence beyond 131K. Report the gap to U, total count of active constraints, numerical stops and worst cumulative excess in every view. Any span exceeding C by more than 10⁻⁹ nats fails verification. Independently check the optimizer with enumerated active sets on generated examples, including zero masses, repeated successors and near ties.

Only the already examined training archive at step 11,394 with the 65K neural input is a descriptive rehearsal. It has 36 reciprocal pairs, three English and 33 math. The near index uses the existing boundary at 65,280 and therefore coincides with the shortened view. Preserve this distinction. No choosing checkpoints, fitting, held-out access, training credit, standalone 524K run or speed claim follows from these comparisons. Sparse successor matches can help copying without demonstrating long-range reasoning.
