# Can prefix counts improve a one-pair copy reader?

[Registered design](DESIGN.md) · [Aggregate evidence](evidence.json) · [Counter](counter.py) · [Address update](address.py) · [Independent calculation](recheck.py)

**The frequency adjustment failed its linked-answer requirement.** It reduced mean lexical loss by 0.001740 nats per suffix token but lost seven related-key answers and changed the number of wrong acceptances from five to ten. Keep the adjustment out of the model.

## What changed

The [earlier placement result](../placement_bound/README.md) identified a limit for a reader using token equality only. Here each candidate ID receives one extra feature, the number of earlier occurrences outside the two retrieved pages and the recent query page. At the start of each block we compute this from one cumulative table. Removing the local occurrences avoids using the evidence itself as external frequency. The support selector, FP32 reader, page totals, fallback, mask of four active slots and number of page lookups stay fixed. No displacement or target enters the adjustment.

On 3,072 ordinary FIT rows the lowest suffix loss was at θ = −1, the lower end of the registered grid. This divides each address weight by one plus the external count and renormalizes within its own page. The control shuffled the counts across distinct retained IDs, sharing one permutation across slots. Its best exponent was zero, so the **fitted shuffled control equals the original**. The two comparisons offer a single piece of evidence. We did not extend the search grid.

Each arm mixes its address distribution with a smoothed count-unigram fallback at the same block boundary. The count table uses 248,070 unsigned 32-bit entries, or 992,280 bytes per stream. It needs 32 increments per committed block. No additional historical pages are fetched. The lookup, exclusion, within-page normalization, pooling and reading of fallback probabilities still cost work.

## Unmodified ordinary text

We scored 3,072 ordinary training rows from a different packet. Each contributes eight blocks of 32 tokens at the end of a 16,384-position row. The first four slots of each block can use the copy branch. Loss on the remaining 28 is shared. All figures are mean negative log likelihood in nats per token.

| Predictor | Active 98,304 | Inactive 688,128 | All 786,432 |
|---|---:|---:|---:|
| Count fallback alone | 8.427061 | 8.436592 | 8.435400 |
| Original reader | 8.318742 | 8.436592 | 8.421860 |
| Adjusted reader | 8.304824 | 8.436592 | 8.420121 |
| Fitted shuffle | 8.318742 | 8.436592 | 8.421860 |

The paired 95% interval for adjusted minus original across all slots was [−0.001938, −0.001545]. Of 3,072 packed rows, 1,378 got better, 1,693 got worse and one tied in the recorded calculation. The average improvement came from the magnitude of the changes. The 10,000 draws resample whole packed rows, with no training-seed uncertainty.

## Linked questions on that packet

| Task | Questions | Original exact | Adjusted exact | Original accepted exact / wrong | Adjusted accepted exact / wrong |
|---|---:|---:|---:|---:|---:|
| Span | 6,592 | 6,366 | 6,366 | 2,166 / 0 | 2,166 / 0 |
| Related | 4,080 | 3,697 | 3,690 | 2,093 / 5 | 2,088 / 10 |
| Update | 2,448 | 2,371 | 2,371 | 951 / 0 | 951 / 0 |
| Arithmetic | 3,264 | 0 | 0 | 0 / 0 | 0 / 0 |
| All | 16,384 | 12,434 | 12,427 | 5,210 / 5 | 5,205 / 10 |
| First query only, overlapping | 1,024 | 791 | 791 | 316 / 0 | 316 / 0 |

The adjusted reader gained zero exact answers and lost seven. None was the first query in its row. The [original signature filter](../../../results/icml2027/screens/SIGNATURE.md) was frozen and eligibility was recomputed after pooling. There were 16,192 complete original proposals and 16,193 adjusted ones.

These are lexical scores on a reused **training** packet. The experiment supplies no evidence of a change in neural language-model loss, generation quality or long-context accuracy. The prespecified rule for recommending a neural comparison was not met.

## Verification

The [measured source](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/2ac0c7c4fcd53facaba1f1e5afce1ef7d5730add5c25f96e0e40b5813ae427fd) was fixed before fitting. Both FIT processes agreed before OUT replay. The two OUT processes produced identical evidence. The independent ordinary calculation excluded raw page positions by slicing, counted from scratch, used the scalar page normalizer and pooled each duplicate with high-precision summation. It reproduced all four losses and both interval endpoints within 5 × 10⁻¹² nats using bootstrap multiplicities. Reproduction here is a check on the same inputs.

From `experiments/icml2027` run `python -S -m prefix_counts.review` for public arithmetic checks. For a complete CPU reproduction use the [original training setup](../position_control/README.md). Set `DATA` to the approved training root, `SEL` to the original selector, `GATE_A` and `GATE_B` to the independently produced private signature fits. Use an empty owner-only directory `OUT` outside the repository and training files. Use absolute paths throughout.

```sh
set -eu
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
SOURCE=c84ec52b14fd5f6a1d5a891565c048a4bc0a530ff8949291305c86abc4a4ba00
FIT=c6e59cfd751a2f773c99d8b65c26b902b6e663e0e30f0fa139c4cb09820cbe05
test "$(python -m prefix_counts.worker identity)" = "$SOURCE"
for k in a b
do
  python -m prefix_counts.worker fit --expected "$SOURCE" --data "$DATA" \
    --selector "$SEL" --out "$OUT/fit-$k.json"
done
cmp "$OUT/fit-a.json" "$OUT/fit-b.json"
test "$(sha256sum "$OUT/fit-a.json" | cut -c1-64)" = "$FIT"
for k in a b
do
  python -m prefix_counts.worker score --expected "$SOURCE" --data "$DATA" \
    --selector "$SEL" --pin "$FIT" --first "$OUT/fit-a.json" --second "$OUT/fit-b.json" \
    --gate-a "$GATE_A" --gate-b "$GATE_B" --out "$OUT/score-$k.json"
done
cmp "$OUT/score-a.json" "$OUT/score-b.json"
cmp "$OUT/score-a.json" prefix_counts/evidence.json
python -m prefix_counts.recheck --data "$DATA" --selector "$SEL"
python -m pytest --import-mode=importlib -q prefix_counts/tests
```

The OUT aggregate SHA-256 is `fb36caf8d1ecf769d1ab83a79b18f453a47d642aa69cc32ecd09915b2405f60b`. The source pin covers the worker, feature, score and scalar modules. The checker and alternate replay are separate.
