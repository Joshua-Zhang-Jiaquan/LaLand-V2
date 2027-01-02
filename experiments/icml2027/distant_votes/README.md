# Isolated opening votes on a fixed recent predictor

The [numerical evaluator](__init__.py) accepts one recipient from the
[matched training-source tail protocol](../tail_scope/DESIGN.md). It
does no file access or inference. The caller authenticates the sources,
pairing and reader, checks the allowed geometry against its schedule and
provides the actual 4K neural losses in target order.

~~~python
from distant_votes import evaluate

scores = evaluate(opening, donor, common, targets, native)
~~~

Use 1D uint32 arrays for the two equal-length openings (4,096 through
126,976 IDs, in multiples of 4,096), the common 266,240 IDs and the next
256 targets. The last argument is a float64 vector of 256 finite nonnegative
NLLs. Native sees the final 3,840 prompt IDs and previously accepted targets.
The outputs are **private** float64 vectors, one entry per target.

| Field | Meaning |
|---|---|
| native | Unchanged input NLL, copied |
| recent | Adaptive sparse stack over the common prompt |
| full, exchanged | Same stack on the intact and donor joins, respectively |
| remote, swapped | Online mixture with recent as its base and a separate intact or donor table |
| fixed | Same intact mixture using the initial weights for every prediction |
| length, hits | Winning intact remote key length and count of votes for the observed ID, including duplicates |

All seven likelihoods use nats. The three stacks retain the same 4K local
posterior. Each runs its own [position tracker](../copy_path/DESIGN.md)
and [shorter keys](../backoff_state/DESIGN.md), including any ordered postings
that cross the join. Short keys are gated by that stack's four-ID misses.
Each forecast sees only already accepted IDs. Candidate lists are checked
against direct visible-prefix scans. Restricting either longer four-ID
lookup must recover the common one. Each must recover the local rows too.

The separate table never receives the common prompt or any appended
targets. Query it with the trailing four visible IDs before every prediction.
Both key and successor must lie inside the opening. Take the longest match
length j from 1 to 4, then at most four newest successors of that length.
Do not extend or rerank four-ID matches. The last opening successor is at
least 266,241 positions before any target. A repeated ID alone can convey
a frequency bias.

For each separate expert let B be recent, R the empirical votes and
Q = (1 − w) B + w R. Set w to 1/2 at j = 4, 1/32 for shorter matches,
and zero for no match. Each online comparison starts with equal odds.
Score with the current weights, then add log Q minus log B at the accepted
ID to the log odds. The expert sequences share a single recent trajectory.
At any prefix from reset the online probability product telescopes to
half the sum of the B and Q products. It is therefore at least half the B
product. Check the log(2) cumulative excess bound for both online paths
and at each adaptive stage of the sparse stacks, with 2 × 10⁻¹⁰ nats of
numerical tolerance. The fixed mixture only has the per-step upper bound
−log(1 − w/2). The audit independently checks the remote lists by growing
suffixes one ID at a time, and both mixture scores with unnormalized
64-digit Decimal sequence products.

## Cost and checks

For opening length E, four stable ordered tables require O(E log E) build
work. Their arrays occupy 16(4E − 10) bytes, at most about 7.75 MiB for
one opening. Queries use up to four binary searches and at most four votes.
Only one opening table is built at a time. The common and joined stacks
also require full continuation indexes and short-key arrays, with linear
storage in history length. Prefix scans, sorting workspaces, Python storage,
Decimal checks and caller inputs are additional. Direct scans can read the
whole visible history at every target. This audit gives no decoder latency
or memory advantage.

From `experiments/icml2027`, run with NumPy and the standard library.

~~~bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s distant_votes/tests -v
~~~

Synthetic tests use no model or captured text. The method cannot detect an
incorrect neural crop from scalar likelihoods, establish unseen source
content or determine whether neural state used distant evidence.
