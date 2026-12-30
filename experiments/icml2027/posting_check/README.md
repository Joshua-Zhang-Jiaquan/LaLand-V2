# Checking a second historical page

**A small change to the singleton check can recover some legitimate matches.** In 132 generated challenges, 89 runs satisfied exact page uniqueness. The [original rule](../direct_match/guard.py) recognized 41. The [two-entry check](guard.py) recognized 86, with zero acceptances among 43 true repetitions. Three valid runs still failed when more than two pages shared a bucket. These deliberately constructed counts measure logic and coverage. They do not estimate how often the problem occurs in natural language.

[Prospective design](DESIGN.md) · [Generated measurements](evidence.json) · [Independent oracle](fixtures.py) · [Existing index](../bridge_probe/index.py)

## Why the check works

A local match has already identified the source page and a run of 5–12 IDs. Group its distinct bigrams by the existing 20-bit posting slot. The visible query stays outside history. A count of one is enough because the source itself occupies that slot. If a slot spans two pages, the two stored posting IDs name **all** possible witnesses. A literal comparison on the other page distinguishes the same bigram from a different bigram mapped to the same slot. More than two pages cause abstention.

Under an accurate index, any acceptance has all the matched bigrams confined to the source. Every original singleton remains accepted. If no slot holds over two pages the decision agrees with an exhaustive scan. The check cannot recover a missing source page, fix an incorrect continuation, prove the key is complete, or diagnose all stale index entries. A near-key answer may be unique and wrong.

## Logical work

The [reader](guard.py) uses the existing table and raw archive. It reads the known source run and one count per distinct bucket. On overflow it reads zero posting rows. Otherwise it gathers one two-ID posting row per count of two and deduplicates the other pages. The limit is eleven rows and eleven extra raw pages. These account for 44 bytes of stored posting IDs and 704 bytes of int32 page payload, excluding the source run, frequency reads, scratch and cache traffic.

Across one pass of all generated cases, the check read 107 additional posting rows and 105 other pages, totaling 428 and 6,720 bytes of payload. Forty-seven cases needed no additional page, 83 needed one, and two used all eleven. Tests log actual reads and reject observable inconsistencies. The check assumes the index represents the same committed prefix throughout. It requires no new persistent table. Accelerator bandwidth, latency and total serving cost have yet to be measured.

## Sensitivity to longer histories

Condition on an otherwise eligible eight-token run with seven distinct buckets, confined to its true source. Assign each unrelated historical page fifteen independent uniform draws among 1,048,576 slots. This deliberately removes real repetition, nonuniform language and routing errors. Each length enters an occupancy formula. No model or input of that length was evaluated for this table.

| Prefix positions in the formula | Unrelated pages | Original acceptance | Two-entry acceptance |
|---:|---:|---:|---:|
| 4,096 | 254 | 97.489% | 99.995% |
| 16,384 | 1,022 | 90.272% | 99.926% |
| 65,536 | 4,094 | 66.368% | 98.851% |
| 131,072 | 8,190 | 44.038% | 95.639% |
| 262,144 | 16,382 | 19.390% | 84.652% |
| 524,288 | 32,766 | 3.759% | 55.417% |

The registered difference at 524,288 is **51.658 percentage points** in this model. Treating duplicate hits on the same other page as separate pages gives a conservative lower bound of 55.416% on the new acceptance rate. Varying the number of distinct buckets from four to eleven changes two-entry acceptance at that length from 71.369% to 39.550%. This probability is conditional on a valid local match already being available. It is unrelated to the unconditional chance of recovering a distant answer.

The [first calculation](occupancy.py) counts ordered outcomes on one page. If `i` target slots were hit on earlier pages and `j − i` first appeared on this page, the next draw can leave the state unchanged in `B − k + j − i` ways and enter a new slot in `k − j` ways. Here `B` is the table size and `k` the number of target slots. Hits on the `i` earlier slots fail. Raise the resulting transition matrix to the number of unrelated pages. The [second calculation](alternate.py) assigns mutually disjoint subsets of target slots to pages and counts page outcomes by inclusion and exclusion. The two agree across all 18 settings. The original acceptance probability also equals `(1 − k / B)^(15 × pages)`.

## Reproduction

Run from the repository root with Python 3.12 and NumPy 1.26.4. The fixture generator, the exhaustive comparison and all 43 tests use CPU only. Generated inputs cover all 36 legal source offsets and widths, two append schedules, actual repetitions, overflow and collisions. The full generated execution uses at most 16,384 positions. The two independent executions produced the same [aggregate](evidence.json) with SHA-256 `ef3a0cbcf00994616dd64e882c5f1dcb3ce907028defbf8e813bbff12eed2442`.

```bash
set -eu
export PYTHONPATH="$PWD/experiments/icml2027"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
base=experiments/icml2027/posting_check
python -m pytest -q --import-mode=importlib -p no:cacheprovider "$base/tests"
python -m posting_check.study | cmp - "$base/evidence.json"
```

Keep this change separate from the frozen comparison and the primary reader. Any future reader change would need matched natural-text and answer controls, including stale and partial keys. A higher local acceptance rate alone cannot establish better language modeling.
