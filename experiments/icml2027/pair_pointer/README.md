# Companion-page interference

A frozen [Relay](../chain_pointer/README.md) can transfer attention to a second page through filler shared after an otherwise correct direct answer. Two records matching different parts of the visible text can also compete before the second pass. This exploratory repair learns 30 coefficients on independent synthetic records. The source reader's 1,030 weights stay fixed. No real packets, checkpoints, held-out examples or training jobs were accessed. This experiment has no campaign slot.

## Mechanism

The [reader](reader.py) consumes exactly the supplied historical pair and final clean page. Every ID feature uses equality. The only page metadata are the supplied order and relative chronology. The scorer receives no labels, key boundaries, answer identity, absolute token offsets or task indicator.

1. Normalize direct token addresses separately within each page. Reward matches to visible symbols absent from the other page. Evaluate how completely each candidate can emit the frozen reader's learned displacement distribution within its own valid positions.
2. Learn a two-page competition from the difference in match strength, fragmentation of diagonal matches, uncommon matches, support and available output mass. Agreement over matched visible positions conditions the effects of page rank and chronology separately. Disabling rank makes the comparison order-equivariant.
3. Project the direct address through the sum of the trained emission kernels. This predicts a soft distribution of relevant source positions before observing any output. In each direction, compute cross-page matches weighted by broad proximity, predicted exposure and query-distinct predicted exposure. A learned transfer term also accounts for the available output mass on the destination page.
4. Combine both directions before the final address projection. Off-page and unavailable mass return to fallback. Exactly flat untrained filters abstain. Only the final duplicate-pooled answer probability or the fallback probability for missing answers contributes to training.

The model adds 120 bytes of FP32 coefficients. It uses 512 visible and 256 cross-page ID comparisons. Its five 16-step diagonal scans have sequential overhead. The broad exposure, direct and transferred emission-capacity products and final projection use 17,920 dense multiply-accumulates per block, excluding feature scoring, reductions and duplicate pooling. There are no additional archive accesses. No latency or speed claim follows from these operation counts.

## Frozen comparison

[Training](fit.py) uses AdamW with learning rate 0.055, betas (0.9, 0.95), zero weight decay and norm clipping at 1. Three independent runs start at seeds 355000, 357000 and 359000. Each receives 400 batches of 32 fresh examples. The [fixtures](fixtures.py) randomize key lengths, token identities, chronology, page order and record positions. Evaluation uses a disjoint alphabet and odd starts in place of even starts where space permits. Each condition below totals 768 synthetic trials from three independent groups of 256. Success requires all four tokens, or four abstentions when the key is absent.

| Synthetic condition | Frozen full | Frozen first only | Frozen no relay | Frozen no age | Repaired | Repaired no rank |
|---|---:|---:|---:|---:|---:|---:|
| Direct with unrelated record | 768 | 407 | 768 | 768 | 768 | 768 |
| Shared filler after a value | 0 | 377 | 768 | 0 | 768 | 768 |
| Duplicated, misaligned separator also in prompt | 0 | 332 | 682 | 0 | 768 | 768 |
| Common start of two values | 0 | 392 | 768 | 0 | 755 | 755 |
| Stronger match at the end of a neighboring page | 0 | 396 | 0 | 0 | 768 | 768 |
| Dominant common phrase in both pages | 0 | 0 | 0 | 0 | 768 | 768 |
| One-symbol competing key | 767 | 372 | 767 | 767 | 705 | 725 |
| Replacement under the same key | 768 | 363 | 768 | 0 | 768 | 768 |
| Replacement with shared trailing filler | 0 | 367 | 768 | 0 | 768 | 768 |
| Replacement with one extra matching prefix symbol | 384 | 380 | 384 | 384 | 582 | 767 |
| Indirect chain | 768 | 0 | 0 | 768 | 768 | 768 |
| Indirect chain with shared filler | 661 | 0 | 0 | 661 | 768 | 768 |
| Absent key | 768 | 768 | 768 | 768 | 768 | 768 |
| Missing second link | 0 | 391 | 0 | 0 | 0 | 0 |

A first-only run drops the second ranked candidate, even when it contains the only relevant record. Missing-link abstentions under that control can therefore arise from hiding the primary record. The supplied pair remains unchanged for all other comparisons. The older two-chain near-key switch test stayed at 768/768 for both keys in both orders. Disabling transfer or its predicted-exposure features reduced ordinary chain success to zero. Removing the uncommon-match feature reduced the dominant common phrase case to zero. Without age, the repair solved 404/768 replacements and copied the stale value on 364.

**Order sensitivity.** Some prompts contain two plausible independent records or nested matches. In these deliberately ambiguous cases the generator places the intended record first with probability 0.95. This is a simulated rank prior. Holding the contents fixed and randomizing this order exposes the dependence on rank.

| Ambiguous records | Rank prior | Reversed order | Balanced order | Rank disabled under prior |
|---|---:|---:|---:|---:|
| Two independent matches | 738 | 31 | 419 | 335 |
| Nested matches | 695 | 70 | 393 | 389 |

**Limitations.** The repair sacrifices some near-key discrimination. It solved 612/768 strict paired near-key switches in both orders compared with 767 for the frozen source. It still cannot infer an absent link, an unseen field order or an answer meaning from two identical inputs with conflicting targets. Unknown real rank reliability, answerability, language interference and downstream generation remain open. Compare the order-free control independently before attributing a gain to the reader.

All metrics, swapped-order checks, training curves and parameter digests are available for [replica 0](evidence/cpu_0.json), [replica 1](evidence/cpu_1.json) and [replica 2](evidence/cpu_2.json). Reported NLL floors probability at 1e−12. The first synthetic replica's [adjustment](evidence/paired_0.json) and full receipt were regenerated byte-for-byte.

## CPU replay

Use the existing [Pair and Prediction interfaces](../chain_pointer/reader.py). The loader validates both the original reader and the new parameters. Given clean int64 CPU prefixes of width divisible by 32 and two absolute historical page indices per row, the public helper checks the prefix fence. Missing pages use −1.

```python
from chain_pointer.reader import read_prefix
from pair_pointer import frozen_reader

model = frozen_reader()
pair = read_prefix(prefix, selected)
prediction = model(pair)
tokens = prediction.top(pair)
control = model(pair, no_rank=True)
previous = model.source(pair)
```

The address tensor has shape [B,32,32], with destination slots followed by page-major source positions. Only the first four output filters received supervision. Predictions of −1 indicate fallback. Optional interventions are `no_rank`, `no_age`, `no_relay`, `no_projection` and `no_unique`. The [test suite](tests/test_reader.py) covers finite differences, strict prefix isolation, masked records, permutation controls, ID relabeling, a scalar alignment reference and complete replica 0 scoring.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider experiments/icml2027/pair_pointer/tests
out=$(mktemp -d)
python -m pair_pointer.probe --replica 0 --out "$out/cpu_0.json" --weights "$out/paired_0.json"
for i in 1 2
do
  python -m pair_pointer.probe --replica "$i" --out "$out/cpu_$i.json"
done
```
