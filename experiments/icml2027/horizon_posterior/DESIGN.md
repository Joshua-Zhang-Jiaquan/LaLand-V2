# One lookup and three horizon posteriors

Register before any observations. Use one common neural distribution P at
each slot, a 524,288-ID history including the last 256 forced successors,
and exactly one full visible lookup per slot. Start fresh at 524,032.
The caller supplies up to four postings in descending absolute successor
order and is responsible for authenticating the lookup against its prefix.

Use [crop](../dual_history/__init__.py) with fixed left boundaries 520,192,
258,048 and 0. This removes keys crossing each boundary and clips match
extensions before [selecting the longest ties](../suffix_cache/engine.py).
Keep repeated successor IDs with their empirical frequencies. For a masked
history, first crop to the buffer and translate retained positions back to
absolute coordinates without restoring clipped lengths. Use that one row
throughout the masked prediction.

## Predict, then observe

On each horizon j, Qⱼ is (P + Rⱼ)/2 for the sparse tied-winner distribution
Rⱼ, and P on no posting. Child Cⱼ is the unchanged online posterior over P
and Qⱼ with equal starting mass. Keep exactly three child states and update
each after every observation. All outer paths use the **same three** current
child predictions, including their entire past history.

* Equal mixes current children uniformly at every prediction.
* Global starts uniform over the three children and updates by their current
  likelihoods after every observation.
* Conditional starts four separate uniform outer weight vectors. Choose by
  the best full visible match before the outcome, in order of no posting,
  length 4–7, length 8–15, length 16. Only that vector updates.
* Final starts uniform over Global and Conditional. Update after each outcome
  using their respective pre-update likelihoods. Equal is descriptive only.

Return all seven complete predictive distributions as the log coefficient
of P and log increments on a sparse union of at most four successor IDs.
Only observation accepts the target and its neural NLL. No future postings,
target-based routing, per-bin child resets, validation fitting or tuning.

## Sequence guarantee

For any prefix from fresh initialization, write products of one-step
conditional probabilities with the same letters. Bayesian updates telescope
to Cⱼ = (P + Qⱼ)/2, G = (C₁ + C₂ + C₃)/3 and F = (G + K)/2, where K is
the conditional predictor's sequence probability. K is valid because the
active bin and all its component forecasts depend only on the prefix. F is
at least Cⱼ/6 for every j, hence excess cumulative NLL is at most log(6)
against the best single child and at most log(12) against P via that child.
In fact every Cⱼ is at least P/2, so G is at least P/2 and F at least P/4.
The tighter neural bound is log(4). All logarithms are natural. These are
real-arithmetic bounds on the reset suffix, not sliding-interval guarantees.

The three child log odds, three global, twelve conditional and two top-level
log weights are fixed-size state. Each step scans at most four postings
per horizon. Only the existing index and neural model depend on history or
vocabulary size. No accuracy, speed or scale advantage follows from the bound.
