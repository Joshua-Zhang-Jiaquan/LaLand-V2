# Causal odds state

[Registered protocol](DESIGN.md) · [Implementation](state.py) · [Generated checks](tests/test_state.py)

Create a separate state per reader, document and policy. Supply group
statistics in **listed, other seen, unseen** order. Both the mass and
the highest token probability in each group are absolute probabilities.
A missing group has zero mass and zero peak. Give the within-group
winner its original integer tie priority. Lower priorities win exactly
equal FP64 peaks. Equal priorities fall back to the lower group index.

~~~python
from math import log
from mass_feedback.state import POLICIES, State

state = State("tree")
mass = [.55, .30, .15]
peak = [.23, .07, .01]
new_mass, new_peak, winner = state.predict(mass, peak, [10, 11, 6])

# Accept a token only after predicting. Here it belongs to other seen.
group, original_nll = 1, -log(.04)
adjusted_nll = original_nll + (log(mass[group]) - log(new_mass[group]))
state.observe(group)
assert state.state_bytes == 112
~~~

The returned arrays are independent FP64 vectors. Reuse the original
winning word in the selected group. Keep the parentheses in the loss
calculation so the original policy adds exactly zero. To separate the
two components, the conditional loss is `original_nll + log(mass[group])`
and the adjusted between-group loss is `-log(new_mass[group])`.
Do not take logarithms of empty groups.

Each prediction must be followed by one observation, including the
final accepted token. Predicting twice or observing before prediction
raises an error. Reject an impossible observation with zero prior mass.
Neither the label nor the correctness of a forecast enters prediction.
No token history is retained.

| Policy | Adaptive posterior bytes | Splits |
|---|---:|---|
| `original` | 0 | Return both input probability vectors unchanged |
| `static` | 0 | Apply the fixed prior at both tree nodes |
| `listed` | 56 | Listed versus residual |
| `novel` | 56 | Unseen versus seen |
| `tree` | 112 | Listed versus residual, then unseen versus other seen |

Bytes count the persistent adaptive parameters only, seven FP64 log
weights per learned node. Python containers, policy metadata, immutable
constants, input and output vectors and pending forecast work are extra.
The pending record holds three native masses and up to two sets of seven
denominators until acceptance. A fresh static forecast equals a fresh
tree forecast. Static never learns from observations.

## Numerical identity

For siblings of native masses a and b compute p = a/(a+b) and
q = b/(a+b) separately. For expert k let r = 2^k and d = rp + q.
The average multiplicative factor for the first child is the posterior
mean of r/d. The second child's factor is the posterior mean of 1/d.
For the tree, multiply factors along each path. Scale both the whole
group mass and its peak by that path's factor, then divide by the same
total to remove FP64 normalization drift. Original bypasses adjustment.
Equal scaling preserves word odds within a group up to rounding.

Learn in base-two log space. On the first child add k minus log2(d)
to each log weight. On the second child add just minus log2(d).
The native child probability cancels during log normalization. This
keeps the log weights of rare experts finite even when their current
linear weights underflow. Deterministic and unvisited nodes retain
their exact previous bytes. Zero native probabilities stay zero. No
epsilon is added. If a strictly positive product rounds to zero, the
array returns the smallest positive FP64 subnormal. Beneath that
representation limit exact ratios cannot be expressed.

For any fixed sequence of accepted words the tree's marginal likelihood
equals the mixture over all 49 pairs of fixed experts. The two node
posteriors factor because a residual observation contributes one
likelihood to each node and a listed observation contributes only at
the root. The unchanged predictor has prior weight one quarter in
that mixture and one half for a single adaptive node. The cumulative
excess loss is therefore at most log(4) for tree and log(2) for listed
or novel in exact arithmetic. Verify the bound per document. Static
resets its prior every step and has no such sequence guarantee.

## Generated verification

Run from `experiments/icml2027` under Python 3.11 or newer and NumPy.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 python -B -m unittest discover -s mass_feedback/tests -v
~~~

The oracle enumerates the joint paths using rational probabilities on
a nine-word vocabulary. It checks every word's log loss, group winner,
marginal likelihood and posterior product. The remaining checks exercise
causal ordering, input and output mutation, every prefix of generated
256-step documents, ties and their adjacent FP64 values, empty groups,
deterministic updates and recovery from temporary linear underflow.
These checks establish arithmetic on generated examples only.
