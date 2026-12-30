# A unique phrase can still point to the wrong answer

**Keep the reader unchanged.** With the correct page supplied, the two-page check certified 720 of 720 direct phrases in the crowded panel. The one-page check certified none. Running the actual lexical search erased the entire gain. Neither variant found a single correct direct address there. The existing postings failed to retain the evidence among the two returned pages. In other layouts a unique match could still extend into the wrong part of a record or supply a stale value.

[Predeclared comparison](DESIGN.md) · [Measurements](evidence.json) · [Verifier](review.py) · [Independent raw-ID reference](oracle.py) · [Earlier phrase postings](../phrase_index/README.md)

These are generated prefix tests. They use no trained weights, prompt answers during retrieval, new held-out material or GPU execution. They measure the selected four-ID address before any decoder. The same families have been used in related experiments.

## When the source page is given

A complete repetition must share every adjacent pair with the matched phrase and hence occur in every corresponding bucket. The input to [the verifier](guard.py) includes the source page. Take the least frequent bucket, resolving ties from left to right once. If the count is three and the source predates both recent postings, these three pages exhaust the bucket. Checking the two recent pages is sufficient. If the source occupies a retained slot, the older page is unknown and the verifier abstains. Count four or above also forces abstention. Accidental bucket sharing may cost a decision. It cannot make a complete repetition disappear given a valid history. This establishes **page uniqueness of the chosen run** only.

Each cell contains 720 prompts for a known eight-ID key. The first two columns require uniqueness of all adjacent pairs, first by bucket count and then with the earlier [raw-pair check](../posting_check/README.md). Both phrase rules use the same minimum bucket. Each revision condition includes the key on another page.

| Placement and history | All buckets | Raw pairs | One other page | Two other pages | Exhaustive |
|---|---:|---:|---:|---:|---:|
| Direct or rival, short or neutral, each | 0 | 0 | 720 | 720 | 720 |
| Direct or rival, crowded, each | 0 | 0 | 0 | 720 | 720 |
| Revision or stale-first, each history | 0 | 0 | 0 | 0 | 0 |

All 720 primary crowded direct cases had minimum count three. They cost 5,040 count reads, 720 posting rows and 1,440 extra raw pages in total. Each of 16 families gained exactly 45 of 45 acceptances. The supplied-page gain is 100 percentage points, paired 95% interval [100, 100]. The zero width follows from identical changes in every constructed family.

## When the lexical search must locate the page

Here the [same two-slot search](../bridge_probe/conditional.py) selects the historical pages without any knowledge of the key width. A unique longest agreement with the visible page must leave four continuation IDs on that page and contain at least four distinct adjacent pairs. A longer tied alignment or one without room vetoes the attempt. The same proposal goes to all five checks.

Counts use **all 720 prompts per row**, including abstentions. Short has 4,064 visible IDs, and neutral and crowded have 16,352. Short and neutral have identical counts in the table. Acceptance is for the two-other-page policy. In every row the one-page and exhaustive whole-run policies gave the same acceptances on the actual lexical proposals.

| History | Condition | Proposals | Accepted | Correct | Stale | Unsupported |
|---|---|---:|---:|---:|---:|---:|
| Short or neutral | Direct | 720 | 720 | 720 | 0 | 0 |
| Short or neutral | Rival | 720 | 720 | 640 | 0 | 0 |
| Short or neutral | Revision | 0 | 0 | 0 | 0 | 0 |
| Short or neutral | Stale first | 32 | 32 | 0 | 32 | 0 |
| Short or neutral | Indirect | 720 | 720 | 0 | 0 | 0 |
| Short or neutral | Missing | 0 | 0 | 0 | 0 | 0 |
| Short or neutral | Missing with rival | 720 | 720 | 0 | 0 | 720 |
| Crowded | Direct | 0 | 0 | 0 | 0 | 0 |
| Crowded | Rival | 80 | 80 | 0 | 0 | 0 |
| Crowded | Revision | 0 | 0 | 0 | 0 | 0 |
| Crowded | Stale first | 720 | 32 | 0 | 32 | 0 |
| Crowded | Indirect | 0 | 0 | 0 | 0 | 0 |
| Crowded | Missing | 0 | 0 | 0 | 0 | 0 |
| Crowded | Missing with rival | 80 | 80 | 0 | 0 | 80 |

The two-versus-one change in correct direct addresses was zero points [0, 0] in every history. The change in unsupported decisions on missing-with-rival prompts was also zero [0, 0]. All intervals used the same 10,000 whole-family draws. These are pointwise summaries of this construction and provide no population guarantee.

After lexical search the two-page condition never needed to read an extra page. Every local proposal either had a minimum count of one or exceeded three. The whole-run rule selected an incorrect address on every indirect proposal. There were 32 stale choices in each history even though the supplied-key checks rejected every revision. The [generator](../layout_transfer/panel.py) places repeated surrounding IDs by the stale key. A longer exact match can be unique even when the underlying eight-ID key has been revised.

## Verification and reproduction

Of the 132 earlier operator fixtures, 43 have at least one matched bigram on another historical page. Every *whole phrase* occurs on a single historical page. The original rule accepted 41, the raw-pair rule 86 and both whole-run rules 132. The duplicate-key controls and dedicated negative tests are therefore essential. The maximum cost across fixtures and supplied-source comparisons was eleven count reads, one two-ID posting row and two raw pages for the primary rule. The reference checks scan whole histories only for audit.

Two fresh runs of [the study](study.py) matched byte for byte, including 15,120 lexical choices and 8,640 supplied-source checks. At each step the independent checks reconstruct the candidate pair, alignment, previous pair decision, minimum bucket, bounded outcomes, read counts and exhaustive truth. From the repository root with NumPy 1.26.4 and Python 3.12, run

```sh
export PYTHONPATH="$PWD/experiments/icml2027"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
base=experiments/icml2027/phrase_guard
python -B -S -m phrase_guard.review
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider "$base/tests"
python -B -m phrase_guard.study --expected dca6fe5e9eb5a3ba63a390db464373871b9034cc832ac0499926f6dff77cba24 | cmp - "$base/evidence.json"
```
