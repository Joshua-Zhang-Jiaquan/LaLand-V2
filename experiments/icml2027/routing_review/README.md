# Can one index recover both pages without hurting ordinary text?

[Design and admission criterion](DESIGN.md) · [Training coverage](evidence/training.json) · [F1 language](evidence/f1-language.json) · [F2 language](evidence/f2-language.json) · [Linked outcomes and GPU parity](LINKED.md)

**Keep the trained lookup as the control.** A conditional lookup recovered thousands more two-hop evidence pairs. Its 4K text score moved slightly in the wrong direction on both readers. Restoring omitted unigram hits on bypass reduced the loss increase. Restoring omitted bigrams gave a small gain on this small text sample and a larger reduction in math coverage. Neither variant has demonstrated a general modeling benefit.

## What changes

The [original conditional lookup](../one_index/README.md) reserves 16 of 62 posting slots for a second search. The initial 46 slots contain one result per token and two per adjacent pair. The [adaptive rules](../adaptive_postings/README.md) spend the 16 slots on completing the original ranking if the prefix lacks the evidence necessary for a chain. In **bigrams deferred**, both recent postings for all 16 query tokens enter the first pass alongside the final seven bigrams. In **unigrams deferred**, keep both postings for all 15 bigrams, reserving the runner-up for each single token. A failed attempt can still leave an incomplete direct ranking. Each policy selects two historical pages before the same corrected linear and sparse read. All use the same index and checkpoint.

## Training-only retrieval

Each entry counts queries for which both available addresses cover **all required pages**. A revision requires the newer record. A two-hop question requires the intermediate record and the reply. Scoring uses all 49,152 queries in the same three committed training packets. The reader does not see the labels. The evidence file includes first-query counts, each packet separately, wins, losses, bypasses and failures.

| Task | Queries | Native | Conditional | Bigrams deferred | Unigrams deferred |
|---|---:|---:|---:|---:|---:|
| Two-hop | 12,256 | 15 | 10,594 | 10,655 | 10,594 |
| Math | 9,808 | 8,753 | 8,749 | 8,660 | 8,749 |
| Span | 19,744 | 19,067 | 19,064 | 19,069 | 19,064 |
| Revision | 7,344 | 7,117 | 7,117 | 7,117 | 7,117 |

The unigram variant passed the replay criteria. Relative to native it added 10,579 complete two-hop pairs and lost 4 math and 3 span pairs. Against the original conditional policy, every restored pair preserved the complete-evidence indicator in these packets. This is a training-set coverage test. The 16 observations sharing one document are dependent.

## Same-text development measurement

Step 2,048, seed 42. Both flat readers saw 1,073,741,824 training positions. Score all 16 shared unsealed development texts with one immutable prefix per document, 128 prediction blocks and 15,312 target bytes. Macro-average bits per byte over the four domains. Lower is better. Both native and conditional scores reproduced the earlier independent two-policy execution exactly, including all domains and pointer-off values. The lexical policy is independent of the checkpoint, so the changed block counts agree between readers.

| Policy | Changed pairs | F1 | F2 | F1 pointer off | F2 pointer off |
|---|---:|---:|---:|---:|---:|
| Native | 0 | 1.855911 | 1.852881 | 2.162638 | 2.133780 |
| Conditional | 12 | 1.857516 | 1.854117 | 2.162777 | 2.134227 |
| Bigrams deferred | 18 | 1.855383 | 1.851415 | 2.162538 | 2.134119 |
| Unigrams deferred | 8 | 1.857035 | 1.853530 | 2.162849 | 2.134159 |

The unigram policy attempted a chain on 38 of 128 blocks. Eight redirects changed an address. Thirty failed attempts left the native pair intact in this sample. Of 90 bypasses, four restored a pair that would have differed. In math the F2 score rose from 1.77696 to 1.78237 bits per byte. The bigram variant's lower F2 macro loss came mainly from QA. Differences on this small reused sample cannot establish a robust gain.

The ordinary-text replay reproduced every domain value and both pointer settings. It now binds the 16 ordinary documents directly. The earlier header inherited an unrelated linked-question identity. For each comparison, 10,000 paired bootstrap replicates resampled whole documents within each domain and recomputed byte denominators. At F2 the gain over native for deferred bigrams was 0.00147 BPB [−0.00227, 0.00693] and for deferred unigrams it was −0.00065 [−0.00234, 0.00146]. All six live comparisons include zero. These pointwise intervals reflect sample variation within 16 reused texts at one training seed.

## Reproduce the decision

Use the normal research import paths. Keep the training inputs, checkpoint, responses and receipts private. The training commands require exactly the original screen, early and late packets. The verification command authenticates the three aggregate inputs and recomputes the gate before linked replay.

```sh
python -B -m one_index.training --training-root "$PILOT" > "$A"
python -B -m adaptive_postings.training --training-root "$PILOT" > "$B"
python -B -m adaptive_postings.unigram.training --training-root "$PILOT" > "$C"
RESTORED=debb6cd3b5be194ded21b603c42da9bf8f5bbca9f0f20b3b01cd4ff805ea1ede
python -B -m routing_review.training --reports "$A" "$B" "$C" --expected "$RESTORED"
python -B -m routing_review.natural --pilot "$PILOT" --primary "$PRIMARY" --base "$BASE" \
  --checkpoint "$CHECKPOINT" --expected "$PAYLOAD"
python -B -m routing_review.linked --pilot "$PILOT" --private "$ORIGINAL_RESPONSES" \
  --receipt "$ORIGINAL_RECEIPT" --expected "$PAYLOAD" --reports "$A" "$B" "$C" \
  --restoration "$RESTORED"
```

The last command uses the private outputs of [the three-way reader](../one_index/development.py). It recomputes every routing decision on both the full sequence with causal cuts and the incremental index. It rejects differences in ordered pairs, required-page hits, or the original branch flags. On a bypass the resulting address is the native pair. On an attempt the original conditional output applies. This is a replay of frozen outputs. It cannot evaluate the effect of training with the new policy.

One table still costs 6 MiB per row. The [unigram implementation](../adaptive_postings/unigram/README.md) requires 65 raw-ID gathers per archive chunk, two sequential searches, and up to 47 ordered search keys per query. For a segment with an existing archive, the lookup can read both 62 prior words and 62 segment words before retaining 62 postings. These counts do not establish equal runtime. The native and original conditional timings are separate from the two adaptive policies.
