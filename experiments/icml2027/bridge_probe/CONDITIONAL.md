# Preserving direct rank in conditional two-page routing

The previous training-only aggregates informed this diagnostic. **All three
packet results are exploratory**, including the later packet. The selector
fits no coefficients, estimates no thresholds and takes no input from a
training packet before deciding its policy. There is no fresh validation
claim. Rank protection is the primary candidate. A permissive rule is a
secondary comparison.

## Frozen decision

The two searches generate complete page pairs L (ordinary lexical) and G
(guarded 20-bit bridge). Both use only the prefix and share an ID archive.
The decision uses four counts of distinct trigrams.

- F counts the query trigrams in the first page of L.
- C counts the query trigrams in both pages of L.
- A counts the query trigrams in the first page of G.
- R counts trigrams shared by the pages of G for which neither adjacent
  pair occurs in the visible query.

Use the weaker chain link S = min(A, R). Keep L when S ≤ C. When S > C and
the first lexical page occurs in G, use G with that lexical page first.
Otherwise the **protected** rule retains L. The **permissive** rule also
allows a complete swap to G when S > F. Neither rule synthesizes a mixed
pair. A missing slot defers to the lexical control. Only the final pair would
enter a K/V read, correction or refinement loop.

The gate has no special tokens, task flags, time thresholds, page offsets,
labels or locations as numerical features. A structural equality test
checks whether the same page appears in both routes. Each original lookup
retains its own ordering policy, including lexical recency weighting.
The gate is invariant under consistent renaming of ID values. Hash collisions
and the bridge's original content-order tie-break can still change a
candidate set after such a renaming.

## Controlled replay

Run from the checkout root on the same three checksum-pinned training
packets described in [TRAINING.md](TRAINING.md). The reader imports the
existing allowlist, checksum verification and alignment checks. Only
successful aggregate stdout is intended for sharing. The directory and
command history should remain private.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bridge_probe.conditional_training --training-root "$TRAINING_ROOT" > conditional-coverage.json
```

The four methods share the same query eligibility and role counts.
Compare the direct and guarded counts to the earlier replay before
interpreting new results. Gains and losses are paired against lexical.
`either_pair` counts the best achievable coverage for a hypothetical
perfect decision between L and G. `either_preserving_first` requires the
first page of L to remain first, allowing reordering of G. Both measures
are computed after routing and use the annotated support only for scoring.
They do not bound selectors that construct a new pair from a wider pool.
Check stale-first updates separately. Protected rank one must match lexical
exactly. Earlier and later queries in the same row are correlated.

## Synthetic checks

```bash
python -m pytest -q -p no:cacheprovider experiments/icml2027/bridge_probe/tests
python -m bridge_probe.conditional_probe --out /tmp/new-conditional-report.json
```

[Generated aggregates](evidence/conditional.json) cover fresh streams
102300–102427. Every condition below has 128 paired streams. Columns count
all required pages recovered. The last column is the achievable count
when preserving lexical rank one and choosing between the two full pairs.

| Condition | Lexical | Guarded bridge | Protected | Permissive | Ceiling |
|---|---:|---:|---:|---:|---:|
| Ordinary related | 0 | 128 | 128 | 128 | 128 |
| Changed query | 0 | 128 | 128 | 128 | 128 |
| Moved records and query | 0 | 128 | 128 | 128 | 128 |
| One-token competitor | 0 | 128 | 99 | 99 | 128 |
| Copied query fragment | 0 | 128 | 85 | 85 | 85 |
| Direct span | 128 | 128 | 128 | 128 | 128 |
| Same-key two-page pair | 128 | 128 | 128 | 128 | 128 |
| Span key after a competing chain phrase | 128 | 0 | 71 | 60 | 128 |
| Span key before that phrase | 128 | 0 | 32 | 32 | 128 |
| Competing chains, target key first | 0 | 30 | 24 | 26 | 24 |
| Overwritten postings | 0 | 0 | 0 | 0 | 0 |

For plain same-key pairs the newer record ranked first in 119 protected
and lexical cases, compared with 52 for the bridge. Rank protection can
retain a wrong first page. A competing chain that supports the lexical
first page can replace a correct second page. The one-token competitor
also exposes an overly conservative agreement test. These are substantive
limitations, even if some related questions improve.

## Additional work

Per row the dual index allocates 6 MiB for the bridge, 2 MiB for a compact
lexical index and 2 MiB for the shared raw ID archive. Both indices delay
the latest page. Ingest adds up to 31 lexical events to the 15 bridge
events per page, with separate bounded sorts of at most 31,744 and 15,360
events. Static state excludes temporary arrays.

One dual lookup reads up to 124 posting slots (62 per search), 30
frequency counters, and 128 historical raw pages including four re-reads
for the gate. This is at most 8,192 historical ID bytes plus query reads.
The gate uses six 14×14 trigram comparisons and one 15×15 bigram comparison,
1,401 n-gram equalities plus reductions and Boolean operations. The
lexical branch adds up to 62×16×16 token equalities, 62×15×15 adjacent
tests and duplicate handling. Full comparison with a sole lexical lookup
also needs the two-stage bridge work described in [README.md](README.md).
Both indices are CPU reference implementations. No GPU overhead or
language-model throughput is estimated here.

| Positions | Dual build ms | Bridge median µs | Dual median µs | Dual p95 µs |
|---:|---:|---:|---:|---:|
| 16,384 | 4.96 | 282 | 477 | 787 |
| 65,536 | 15.08 | 302 | 530 | 856 |
| 131,072 | 28.35 | 401 | 625 | 876 |
| 262,144 | 54.76 | 343 | 609 | 888 |
| 524,288 | 108.94 | 458 | 695 | 940 |

Timings are single-thread CPU process time, using 16 streams at each
length (103000–103015), eight repeated queries per stream and alternating
measurement order on the same index. Lookup excludes build time, fixture
generation, label scoring and all model work.

## Training packet replay

The [verified aggregate](evidence/conditional-coverage.json) uses 3,072 linked rows and 16 queries per row. Each number counts queries for which the final pair contains **all** the required pages, except for the stale-first row. Lower stale-first is preferable. The direct and bridge columns replayed the [earlier counts](evidence/training-coverage.json).

| Task | Queries | Direct | Bridge | Protected | Permissive |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 9,808 | 8,753 | 8,619 | 8,754 | 8,754 |
| Related keys | 12,256 | 15 | 11,190 | 10,958 | 11,000 |
| Span | 19,744 | 19,067 | 8,023 | 19,009 | 19,006 |
| Latest value | 7,344 | 7,117 | 6,747 | 7,112 | 7,111 |
| All | 49,152 | 34,952 | 34,579 | 45,833 | 45,871 |
| First query only | 3,072 | 2,221 | 2,217 | 2,911 | 2,911 |
| Stale first on updates | 7,344 | 1,523 | 3,439 | 1,523 | 1,523 |

The primary protected policy gained 10,944 complete sets and lost 63 relative to direct lookup. Coverage rose from 71.11% to 93.25%. The improvement was concentrated in related keys. We retained the protected rule for [development](../../../results/icml2027/screens/CONDITIONAL.md) as planned. The secondary permissive result does not change that choice. No network weights or answer targets enter selection.
