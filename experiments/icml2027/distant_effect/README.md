# Paired evidence for distant openings

This reducer scores a complete panel under the [training-source protocol](../tail_scope/DESIGN.md). The caller authenticates the inventory, distinct parents, same-tag exchanges, ordering, checkpoint, prediction rule and all seven commitments before reduction. No text, model or individual score leaves the reducer.

Use the frozen F2 reader at step 11,778 with the same 3,840-token neural crop. Exchange only the distant opening across recipients. Each recipient has 266,240 common history tokens before its 256 scored targets. The nearest opening token is at least 266,241 positions away.

## Input and checks

`from distant_effect import aggregate, verify, report` exposes an in-memory API.

- Call `aggregate(domain_pairs, metadata)` once after all 20 reciprocal pairs have passed eligibility. Supply a list of `(domain, left, right)` tuples in [schedule order](../paired_tails/README.md), one `zh` pair followed by 19 `math` pairs. Never replace or omit a pair. Incomplete or malformed input raises `ValueError`.
- Each side is a dictionary of nine finite, nonnegative `np.float64` vectors of shape `(256,)` in causal order. NLLs in nats are `native`, `recent`, `full`, `exchanged`, `remote`, `swapped` and `fixed`. Full and exchanged use adaptive pooling with the intact and donor opening respectively. Remote and swapped adapt trust in isolated intact and donor votes over recent. Fixed uses a fixed prior for intact opening votes.
- The other vectors `length` and `hits` are integer-valued from zero through four, for the intact opening only. Length zero requires zero target votes and equality of both remote and fixed with recent to 2e−10 nats. For remote and swapped separately the cumulative NLL excess over recent must stay at most log(2) plus 2e−10 at every prefix, restarting per recipient. The maximum includes the empty prefix.
- `metadata` contains lowercase SHA-256 hex strings under `protocol`, `source`, `numerical`, `inputs`, `capture`, `checkpoint` and `parent`. Keep individual identifiers and scores private. The return value is a JSON-safe aggregate.

## Decision and interpretation

Average each difference over the 512 targets of each reciprocal pair. Resample 20 whole pairs with replacement 10,000 times using one PCG64(42) index matrix, without stratification. For each draw take the maximum absolute deviation from the observed mean across recent − remote, swapped − remote and full − remote. Add and subtract its linearly interpolated 95th percentile from each observed mean. Only three strictly positive lower bounds pass. A positive difference favors the right side.

The other differences and both domains are descriptive. Pair signs treat absolute differences up to 1e−12 nats as ties. For each contrast separately remove up to three largest positive pair differences and report the remaining mean as a sensitivity check. Neither signs nor trimming change the decision.

Coverage uses the intact opening. Active selections have positive length. Direct support means at least one target vote. Misses are active selections without direct support. No direct support includes misses and inactive selections. A conditional difference averages only the selected targets and is null on empty cells. Each contribution divides their summed difference by all 10,240 targets.

The Chinese slice summarizes only one pair. Shared sources and reuse of training parents limit inference. This audit cannot establish performance on an independent test set or a longer learned neural window.

## Verification

`verify(result, metadata)` checks an aggregate against independently supplied commitments. `verify(result)` and `report(result)` validate schema, arithmetic, bounds, partitions and the joint decision. Public verification cannot authenticate private input order or recompute pair signs, prefix maxima and bootstrap draws from compressed totals. Full reproduction needs the authenticated in-memory vectors.

Run from `experiments/icml2027` with a separately trusted file digest. The first command needs only the Python standard library. The generated unit tests also use NumPy.

```sh
python -BS -m distant_effect --result result.json --sha256 "$SHA256"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s distant_effect/tests -v
```
