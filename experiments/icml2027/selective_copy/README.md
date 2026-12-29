# When should a fixed pair reader abstain?

**Synthetic finding.** An 18-feature confidence model retained 4,461 of 4,542 correct complete copies on fresh trials from familiar task families. It reduced errors from 2,143 to 87. On seven unfamiliar families it retained just 909 of 3,710 correct copies, and its probability calibration deteriorated. Identical observable inputs with different required answers defeat every tested rule.

This diagnostic uses only artificial IDs and the frozen [paired reader](../pair_pointer/README.md). No corpus, training packet, development example, language checkpoint or GPU job is involved. Prose-like sequences are symbolic stress tests. The numbers give no estimate of natural text interference, downstream generation or real calibration.

## Decision and controls

[The gate](gate.py) gets a single committed pair, the last visible page and the frozen reader's predicted address distribution. The four trained destination filters must all propose IDs. Incomplete candidates receive score zero. For complete candidates the fitted probability estimates whether **the entire proposed reply is correct**. Acceptance preserves every original address. Rejection sends all probability to fallback.

- The raw confidence multiplies the duplicate-pooled probabilities of the four proposed IDs. This independence approximation can be overconfident. Platt scaling fits the logit of that product.
- Seven address features include the product logit, minimum, mean and standard deviation of the per-slot probability, fallback mass, strongest single-address mass and page concentration.
- Eleven prefix features describe the two longest matches, common match length, fragmented alignments, visible overlap with both and either page, repetitions within and across pages, match density and first-ranked page overlap.
- The joint rule fits all 18 features and an intercept. Full-candidate eligibility also applies to the prefix-only control. The gate has no task, target, arithmetic result, key format or future-token argument. It reads no additional historical pages. The CPU implementation recomputes prefix equality and overlap statistics on the same IDs.

Each of three independent streams uses 4,608 fitting examples and 3,072 separate cutoff examples. [The estimator](calibration.py) fits standardized logistic regression on complete candidates with a 0.002 slope penalty. On the cutoff split it sorts the scores of the `n` complete but wrong proposals. The cutoff is the 1-based order statistic `ceil(0.95 * (n + 1))`, or one if that rank exceeds `n`. Only scores strictly above the cutoff pass. The design targets 5% acceptance among complete mistakes on similar synthetic mixtures. This quantity differs from the fraction of accepted replies that are wrong. Distribution shift invalidates an extrapolation of either rate.

## Experiments

[The generator](fixtures.py) uses fresh streams for fitting, cutoff selection, scoring and paired falsification. Each scored condition has 256 rows per replica. Core fitting balances six copying families against absent keys, near misses, Zipf sampling, a symbolic transition process, repeated phrases and symbolic sums. The expanded fit keeps the same total budget and adds incomplete neighboring records, competing two-hop chains, absent second links and denser symbolic text. Both fits exclude the final seven unfamiliar families.

For synthetic text the generator ranks 24 historical pages by unigram and adjacent-pair overlap with the final page, using only the prefix. A repeated phrase can appear in the final page and two historical pages while the original continuation remains unchanged. Arithmetic trials encode two operands using random per-row digit symbols. A sum or modular product must require at least one symbol absent from both records. The arithmetic computation only defines the external reference.

### Familiar families, 9,216 rows

| Rule | Correct kept | Errors kept | Brier | Ten-bin ECE |
|---|---:|---:|---:|---:|
| All complete, raw product score | 4,542 | 2,143 | 0.1366 | 0.1308 |
| Product cutoff | 519 | 110 | 0.1366 | 0.1308 |
| Platt cutoff | 519 | 110 | 0.1173 | 0.0713 |
| Address features | 526 | 110 | 0.1061 | 0.0554 |
| Prefix features | 4,499 | 90 | 0.0173 | 0.0297 |
| Joint | 4,461 | 87 | 0.0131 | 0.0231 |
| Joint, expanded fit | 3,699 | 121 | 0.0353 | 0.0549 |

Brier and expected calibration error are computed across all rows before acceptance. The table averages the three equal-sized replica scores. The reports also record log loss floored at 1e−12 and acceptance at a fixed 0.90 cutoff. The prefix-only rule retained 38 more correct copies than the joint model at the cost of three extra errors. Lower aggregate Brier does not determine the best operational threshold.

### Where the rule fails

Entries are counts of correct and incorrect accepts per 768 trials.

| Condition | All complete | Joint | Joint, expanded fit |
|---|---:|---:|---:|
| Direct copies | 768 / 0 | 768 / 0 | 85 / 0 |
| Two-page chains | 768 / 0 | 768 / 0 | 750 / 0 |
| One-token competing key | 702 / 66 | 629 / 38 | 607 / 39 |
| Missing near key | 0 / 552 | 0 / 49 | 0 / 55 |
| Repeated synthetic phrase | 0 / 570 | 0 / 0 | 0 / 27 |
| Symbolic sum | 0 / 767 | 0 / 0 | 0 / 0 |
| Missing second link | 0 / 768 | 0 / 768 | 0 / 6 |
| Competing two-hop chains | 767 / 1 | 28 / 0 | 762 / 1 |
| Unseen repeated separator | 767 / 1 | 32 / 0 | 0 / 0 |
| Unseen competing records | 733 / 35 | 0 / 0 | 0 / 0 |
| Unseen modular product | 0 / 768 | 0 / 0 | 0 / 0 |

Across the four added families the joint rule retained 561 correct and 768 incorrect proposals. Expanded fitting retained 1,520 correct and seven incorrect proposals. The reduction in false transfers came with a severe loss on ordinary direct copies. Across all seven unfamiliar families the raw product Brier was 0.2240. The joint and expanded joint scores were 0.4309 and 0.4243. Low accepted error counts here often reflect abstention on correct answers.

## Falsification by indistinguishable pairs

[The paired checks](report.py) require bitwise identical visible IDs, selected IDs, chronology, raw predictions, confidence features, fitted probabilities and decisions. A hidden replacement makes a direct reply invalid while leaving the observed prefix pages unchanged. In another experiment the external requirement changes from copying an operand to computing a sum. We score the informative subset where the original reply is correct and the alternative cannot be copied. This conditioning is for analysis only.

| Paired condition | Informative pairs | Joint accepts on each side | Expanded joint accepts on each side |
|---|---:|---:|---:|
| Hidden replacement | 768 | 768 | 73 |
| Operand or sum | 405 | 0 | 0 |

Any fixed pair-only rule must emit the same probability `p` for both outcomes. On balanced contradictory labels its mean Brier score is `(p - 0.5)² + 0.25` and log loss is at least `log(2)`. Every accepted pair gives one correct and one incorrect decision. Rejecting all arithmetic-like inputs can therefore also reject valid operand copies. Additional information such as a decoder state conditioned on the wider prefix would be required to distinguish such examples.

## Reproduction

The full reports are [replica 0](evidence/cpu_0.json), [replica 1](evidence/cpu_1.json) and [replica 2](evidence/cpu_2.json). The [first rule set](evidence/rules_0.json) and replica 0 report reproduced byte-for-byte. The loader verifies the coefficient digest and expected paired-reader identity.

```python
from pair_pointer import frozen_reader
from selective_copy import apply, frozen_rules

reader = frozen_reader()
rules = frozen_rules()
prediction, probability, accepted = apply(reader, rules["joint"], pair)
```

Here `pair` follows the existing [prefix-only input convention](../chain_pointer/reader.py). The output is a standalone conditional pointer diagnostic. No existing model or training recipe is modified.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/icml2027"
python -m pytest -q -p no:cacheprovider experiments/icml2027/selective_copy/tests
out=$(mktemp -d)
python -m selective_copy.probe --replica 0 --out "$out/cpu_0.json" --weights "$out/rules_0.json"
for i in 1 2
do
  python -m selective_copy.probe --replica "$i" --out "$out/cpu_$i.json"
done
```
