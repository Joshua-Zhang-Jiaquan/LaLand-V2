# Can a short loop resume a distant continuation after a mismatch?

Freeze before scoring. Use the [final F2 replay](../copy_path/PRIMARY.md)
at step 11,778, 10B positions and seed 42. These are the same 40 packed
development histories, each 524,288 tokens with 256 scored targets.
The original learned pointer, 4K neural likelihoods, local posterior and
keyed full-index predictor stay fixed. Call that last prediction B.
Earlier results informed this hypothesis. No tuning, training, new
evaluation cases, model selection or held-out access.

## One causal intervention

An exact four-token lookup can miss for four steps after an edit.
Use the unchanged full posting list before each observation, at most
four entries, with ties at the longest match of 4 through 16 IDs.

* At **any** nonempty lookup use B exactly and cancel any old repair.
  After observing this target, arm a repair only if *all* winning IDs,
  including recent ones, differed from it. For every winning successor
  position p with p+5 < 258,048, retain all three starts p, p+1, p+2.
  They permit a one-token shift either way or unchanged alignment.
  Keep each hypothesis separately even if starts or tokens coincide.
* At the next four consecutive empty lookups, k = 0, 1, 2, 3, each start s
  predicts Q_s = (31 B + point mass at ID[s+k])/32. This uses the entry
  mass of the original keyed predictor. Start uniformly over hypotheses.
  Mix by current weights, then multiply each weight by Q_s at the accepted
  ID and renormalize. Clear after the fourth miss. No reset at 32-token
  block boundaries. With no active hypotheses return B.
* Reset before the first scored token of each history. Only accepted IDs
  can affect subsequent predictions. Added IDs come entirely from the
  opening, at least 265,985 positions back. The baseline uses its own
  original updates on every observation. Each repair prediction retains
  at least 31/32 of B, so excess NLL is at most log(32/31) nats per
  active target. This is a local bound and can accumulate.

## Paired test

Use control minus repair NLL in nats per target on **all 10,240** targets.

1. **Base** is B alone.
2. **Uniform** uses exactly the intact starts and lifespan, keeping weights
   uniform. Its first repaired forecast must equal the adaptive one.
3. **Exchange** runs the same adaptive loop with its own triggers, misses
   and successor values after swapping exactly the first 258,048 IDs with
   the reciprocal partner. B is still the original intact predictor, also
   on this path. This changes repair opportunities as well as content.

For each contrast average both directions within the ten English and ten
Chinese pairs, weighting pairs equally. Reuse [copy_path](../copy_path/analysis.py)
draws, 10,000 paired within-language whole-pair resamples, PCG64 seed 42.
The simultaneous 95% radius is the 95th percentile of the maximum absolute
centered error across all three contrasts. Require all three lower bounds
strictly positive. Preserve failures and zero support. Report pointwise
percentile intervals, pair signs (tie tolerance 1e-12), medians, omission
of up to three largest positive pairs, language means, first versus later
slots, activation, overlap, coverage and prediction wins descriptively.

Require the authenticated short-reader inputs and byte-identical replay
of the published keyed aggregate before evaluating this intervention.
Check postings by the original strict-prefix scans, and repair against
an independent product of sequence likelihoods. Test future mutation,
interruption, eligibility and normalization on generated cases. Publish
only aggregates. A positive finding would concern continuation loss on
these reused examples. It cannot establish neural reasoning, general
distant-context use, production speed or generalization.
