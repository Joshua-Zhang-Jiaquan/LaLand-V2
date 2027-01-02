# Independent loss check for the four history views

This CPU reference replays the [registered width comparison](../width_trial/DESIGN.md)
on a single document. It uses NumPy and the standard library. It imports no
production index, neural model or streaming scorer.

## Inputs and use

Supply a complete 16,384-ID document as a one-dimensional `np.uint32`
array, with IDs from 0 to 248,069. Each native trace contains 256
`np.float64` finite nonnegative losses in nats, including the trained
pointer. The caller verifies checkpoint identity, source, order and the
identical 256 accepted targets across traces. Each invocation starts
fresh and returns a new 256-element FP64 loss array.

~~~python
from history_reference import losses

c44 = losses(ids, native_4k, 4096)
c416 = losses(ids, native_4k, 16384)
c164 = losses(ids, native_16k, 4096)
c1616 = losses(ids, native_16k, 16384)
~~~

The last argument selects the lookup history, including the suffix.
Each view starts with 3,840 or 16,128 prompt IDs. The left boundary
stays fixed as the observed suffix grows. C(4,16) needs only the 4K
native probability of each accepted ID. This function supplies no
greedy scores and cannot recover an unavailable candidate probability.

## Method

At each prediction, scan the entire visible prefix for four-ID matches
whose successors are already observed. Keep the newest four postings
before extending their left contexts to at most 16 IDs. Longest ties
vote equally. Overlapping keys are allowed. If the four-ID key misses,
scan widths one, two and three independently for their newest four
postings. Start with the shortest nonempty empirical distribution.
Each longer list contributes its empirical counts plus one copy of the
previous distribution for each distinct ID in that list.

The exact and shorter paths have independent, initially uniform
posteriors. Let `b` denote the native target probability and `r` the
vote for that target. Each expert predicts
`((32-k) b + k r) / 32` for `k` in `(0, 1, 16, 30)`. Keep four integer
products per path by dropping the denominator common to all four
experts at each update. The predictive probability uses the ratio of
new and old product sums with that step's denominator restored.

On a miss, cancel the common native factor before updating and add the
supplied native NLL directly to the loss. This remains finite when the
native probability would underflow. On a hit, represent the FP64
exponential as an integer ratio. The products are exact for those
rounded probabilities. Exponentiation, the final ratio and logarithm
still incur FP64 rounding. A completely empty lookup preserves the
native loss and both posteriors.

## Generated checks

From `experiments/icml2027` run the following when host memory permits.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s history_reference/tests -v
~~~

The tests compare each scanned posting and every emitted loss with the
registered streaming implementation. They also compare losses with
[64-digit Decimal products](../calibrated_cache/reference.py) at
absolute tolerance 2 × 10⁻¹¹ nats. Generated cases cover conflicting
successors, overlaps, empty lookups, new IDs, discarded prefixes, suffix
edits, both crop boundaries and very small native probabilities.

The repeated full-prefix scans and growing integer products are for
offline verification only. Their cost cannot estimate serving latency
or memory. This module neither authenticates a trace nor estimates
paired uncertainty or the effect of distant evidence.
