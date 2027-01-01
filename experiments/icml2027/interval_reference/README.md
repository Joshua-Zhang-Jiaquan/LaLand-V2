# Independent interval-copy reference

`from interval_reference import reference` loads the NumPy check of the [registered rule](../interval_copy/DESIGN.md). Call `reference(postings, cut, tokens, base)` once per recipient. Supply 256 newest-first posting rows, the absolute left boundary of the buffered crop, token IDs and 256 FP64 neural losses in nats. Token IDs can be the target suffix or the complete history. With the latter the reference also checks successor visibility and identity. The caller verifies the lookup and matches against the original prefix.

For each eligible cue the marginal assigns the empirical successor distribution a weight of half the current posterior probability. Votes count tied postings with multiplicity. The buffered posterior and both remote posteriors use only accumulated evidence before each prediction. If S is the running sum of log likelihood ratios starting at zero, capped log odds equal the initial log odds plus S minus its running maximum. Each miss costs at most log(2) in log odds. A positive increment above 256 log(2) necessarily returns the capped process to its ceiling, so that sum can safely limit bigger increments to avoid cancellation. The uncapped control keeps the full increments.

The result contains FP64 per-target losses in `buffer`, `capped`, `uncapped` and `fixed`. The 257 entries in `odds` are capped **log** odds including the prior. Boolean `active` records remote admission and `hit` means the observed ID received a positive remote vote.

The [generated tests](tests/test_reference.py) scan causal prefixes and enumerate all contiguous intervals. With a uniform neural model over 2,048 IDs, one correct copy followed by a miss costs the uncapped control 0.688028 nats on the miss alone. Three consecutive misses cost the fixed control 0.248684 nats. Both exceed the quarter-bit budget of 0.173287 nats. Capped worst excesses for those two fixtures are 0.082895 and 0.149911 nats. These examples illustrate the loss guarantee and provide no evidence of trained accuracy.

~~~sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s interval_reference/tests -v
~~~
