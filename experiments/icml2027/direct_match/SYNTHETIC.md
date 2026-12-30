# What a page count can and cannot tell us

Across **252 generated decisions**, requiring a count of one avoided 14 incorrect copies and rejected 56 correct ones. Both rules still accepted every absent near-key example. The distribution gives each constructed condition the same weight. These rates do not estimate the mix of real queries.

[Fixed design](DESIGN.md) · [Generated conditions](synthetic.py) · [Aggregate](synthetic.json) · [Guard](guard.py) · [Independent scan](independent.py)

| Inputs held or changed | Local correct / wrong accepts | Singleton correct / wrong accepts |
|---|---:|---:|
| Same supplied source with an unrelated outside page | 14 / 0 | 14 / 0 |
| Newer replacement outside the supplied pair | 0 / 14 | 0 / 0 |
| Same replacement moved before the supplied source | 14 / 0 | 0 / 0 |
| Agreeing duplicate outside the pair | 14 / 0 | 0 / 0 |
| Partial rival outside the pair | 14 / 0 | 0 / 0 |
| Unrelated bucket collision | 14 / 0 | 0 / 0 |
| Absent key with a shorter persuasive overlap | 0 / 14 | 0 / 14 |
| All 18 conditions | 140 / 28 | 84 / 14 |

The age reversal leaves the two observed pages, the proposal and the historical counts unchanged. It changes the correct action. The count can detect repetition, but it cannot tell whether the proposed value is stale. A hash collision can suppress a valid answer even without repetition. A key that agrees only up to the wrong boundary can cause a false commitment without a second historical occurrence.

The 14 families use key widths five through eleven twice. The source and query shifts, ID relabeling, second slot and repeated four-pair controls all preserved acceptance in both rules. A repeated three-pair run, tie, stronger unusable match, partial record, missing proposal and wrong proposal each produced zero acceptances. Every condition supplies the same two pages to both rules and supplies a four-ID proposal. There is no search, learned pointer evaluation, language model or answer generation. These trials cannot measure end-to-end behavior. They are retained even if the development measurements differ.

The [guard](guard.py) made 1,120 count probes, at most ten per query in these fixtures. The independent implementation reconstructs the longest run with literal substrings and recounts all historical pages. The fixture isolates two supplied pages, two other historical pages and the visible query page. The [cross-check](tests/test_paired.py) prepends a constant page in an unused bucket to align to complete model blocks. All 252 decisions, including probe counts, matched that scan.

## Reproduction

Use the experiment environment and one CPU thread per library. From `experiments/icml2027` run

```sh
python -m direct_match.synthetic | cmp - direct_match/synthetic.json
python -m unittest discover -s direct_match/tests -p 'test_guard.py'
python -m unittest discover -s direct_match/tests -p 'test_independent.py'
python -m unittest discover -s direct_match/tests -p 'test_synthetic.py'
python -m unittest discover -s direct_match/tests -p 'test_paired.py'
```

Two fresh executions reproduced SHA-256 `86b8dffc96fa8b8e96c9039d6ab669eecd231c36a15c74b35dbd4b8d64f06c32`. All 24 checks passed.
