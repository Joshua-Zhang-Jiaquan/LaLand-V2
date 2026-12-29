# Preserve the reader's choice during a frequency adjustment

[Registered training protocol](DESIGN.md) · [Decision rule](score.py) · [Packet checks](packets.py) · [Independent scorer](recheck.py)

The [unrestricted adjustment](../prefix_counts/README.md) lost seven related-key answers. This follow-up measures whether the loss improvement survives a constraint on each of the four proposed copy IDs. Retain a frequency change only in slots where the original proposal, including abstention, remains intact. Also force a shuffled assignment through the same operation. Both counts and shuffle use the same exponent of −1.

## Reproduce the two runs

Use the approved training root, the original protected selector and the two separately sealed [signature lookup fits](../signature_gate/README.md). Run from the repository root with a new owner-only output directory outside the checkout. The program opens only registered training packets. It verifies the earlier selector and calibration before scoring. The score files contain aggregate values and commitments.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
SOURCE=8f001d2809a2d420444ba1c84b79b008e32b8d24a3a0c9a45d8a86be5e981c34
test "$(python -m guarded_counts.worker --identity)" = "$SOURCE"
for run in a b
do
  python -m guarded_counts.worker --expected "$SOURCE" --data "$DATA" \
    --selector "$SELECTOR" --gate-a "$GATE_A" --gate-b "$GATE_B" \
    --out "$PRIVATE/score-$run.json" || exit 1
done
cmp "$PRIVATE/score-a.json" "$PRIVATE/score-b.json"
python -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/icml2027/guarded_counts/tests
```

Identical standalone copy choices and lookup decisions are required by the rule. The method can still affect the top token of a combined neural distribution. The experiment cannot establish a language-model improvement.

## Training results

The constrained reader had **lower mean lexical loss on both packets**. Its guarded shuffle used the same fixed inverse exponent. Every four-slot proposal and lookup decision matched the original individually on both guarded arms. The direct adjustment lost 36 answers on the first packet and none on the second. This supports checking the constrained operation in a frozen model. It gives no causal neural loss, generation or long-context result.

Each packet has 3,072 ordinary rows. The last eight blocks contain 786,432 scored positions, including 98,304 active positions. Loss on all 688,128 inactive slots was identical across arms. Each cell below gives mean negative log likelihood in nats per token.

| Predictor | First active | First all | Second active | Second all |
|---|---:|---:|---:|---:|
| Count fallback | 8.516726 | 8.547833 | 8.373712 | 8.376226 |
| Original | 8.422201 | 8.536017 | 8.278368 | 8.364308 |
| Inverse count | 8.411862 | 8.534724 | 8.266138 | 8.362780 |
| Inverse count with restoration | 8.411723 | 8.534707 | 8.266088 | 8.362773 |
| Shuffled count with restoration | 8.422446 | 8.536048 | 8.277225 | 8.364165 |

| Guarded real counts minus control | First change [95% interval] | Second change [95% interval] |
|---|---:|---:|
| Original | −0.001310 [−0.001479, −0.001144] | −0.001535 [−0.001733, −0.001343] |
| Guarded shuffle | −0.001340 [−0.001568, −0.001116] | −0.001392 [−0.001628, −0.001165] |

All four upper limits fell below zero. The gain was small and uneven. Compared with the original, **more rows lost than gained** on each packet. The first had 1,252 lower and 1,820 higher losses, the second 1,249 lower and 1,823 higher. Larger improvements on the winning rows outweighed this difference. The intervals resample 3,072 whole rows within each packet. Neither new training seeds nor independent corpora are represented.

Of the 98,304 active ordinary slots per packet, the rule restored 155 and 183 under real counts, and 151 and 172 under the shuffle. On the 65,536 linked slots per packet it restored 52 and 4 for real counts, 34 and 8 for the shuffle. These totals include all four proposals even for a three-ID answer.

### Copying on linked training questions

Original and guarded results are identical by construction, including abstentions and wrong acceptances. Each packet contributes 16,384 linked questions. Only the unrestricted arm changed any scored answer.

| Packet and arm | Exact proposals | Accepted correct | Accepted wrong | Wins / losses vs original |
|---|---:|---:|---:|---:|
| First original or either guarded arm | 12,475 | 5,313 | 5 | 0 / 0 |
| First unrestricted | 12,439 | 5,296 | 22 | 0 / 36 |
| Second original or either guarded arm | 12,443 | 5,607 | 10 | 0 / 0 |
| Second unrestricted | 12,443 | 5,607 | 10 | 0 / 0 |

| Slice | First original exact | Second original exact |
|---|---:|---:|
| First question in each document | 783 / 1,024 | 790 / 1,024 |
| Span | 6,392 / 6,592 | 6,285 / 6,528 |
| Related key | 3,732 / 4,080 | 3,739 / 4,080 |
| Math | 0 / 3,264 | 0 / 3,280 |
| Update | 2,351 / 2,448 | 2,419 / 2,496 |

All 36 unrestricted losses were related-key questions after the first query. The guard preserves the original reader's weaknesses, including zero exact math proposals. The [aggregate](evidence.json) includes all task and first-query counts. The two complete runs produced identical bytes with SHA-256 `8ba6cac172f10b8dff97844d1ea17b37ac4fcc2c7f4f25033e33102dce35fbad`. None of the ten training packet pairs shared a recorded row hash, source document, source hash or prefix identity. Repeated formats can still cross packets.

Restoration can be implemented before labels are observed. It adds a second FP32 proposal comparison and selection of the weights per slot. It requires the same count table and no further page search. Time, peak memory and full neural scores need direct measurement.

## Independent verification

The [second implementation](recheck.py) gathered the historical pages again, counted the external IDs from scratch, pooled distinct IDs in FP32 and applied the scalar page adjustment. It reproduced the two packets' active and inactive losses, restored-slot counts and all four paired limits on 1,572,864 ordinary positions. The [public review](review.py) checks source commitments, accounting and the decision from released aggregates. The full package passed 41 CPU tests.

```bash
python -m guarded_counts.review
python -m guarded_counts.audit --data "$DATA" --selector "$SELECTOR"
```
