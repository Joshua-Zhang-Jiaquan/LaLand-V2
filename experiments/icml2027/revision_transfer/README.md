# Revision performance depends on the reader and prompt

[Registered analysis](DESIGN.md) · [Matched GPU reports through step 4,096](evidence/through-4096.json) · [End of 16K](#end-of-16k-at-update-8834)

At 2,147,483,648 training positions per reader, H1 chose the latest version on all 111 linked questions where both versions were available. F2 chose it 87 times. The other 17 answers matched across all four readers. F2 retained the best ordinary-text loss. This points to a specific choice between competing records to investigate before changing the writer.

| Reader | 16K NLL ↓ | Latest / 128 ↑ | Stale / 128 ↓ | Latest given both / 111 ↑ | Latest in separate prompts / 40 ↑ |
|---|---:|---:|---:|---:|---:|
| F1, flat single | 4.6157 | 92 | 30 | 82 | 18 |
| F2, flat corrected | 4.5737 | 97 | 25 | 87 | 21 |
| H1, hierarchical single | 5.0137 | 121 | 1 | 111 | 27 |
| H2, hierarchical corrected | 5.1071 | 119 | 3 | 109 | 27 |

The ordinary-text difference between H1 and F2 was 0.4400 nats per token in favor of F2. H1 used 2.70% less cumulative synchronized update time. All four readers copied 40/40 intact values and 0/40 removed values. Under the unrelated-key control, F1, F2, H1 and H2 retained 40, 37, 38 and 40 correct answers respectively. The linked layout's remaining cases contained only the newer page on 10 questions, only the older page on one and neither on six. For each reader, the first ten were correct, the next one was stale and the remaining six produced other answers.

## When the difference appeared

| Step | H1 − F2, linked latest rate | 95% interval | H1 − F2, separate latest rate | 95% interval |
|---:|---:|---:|---:|---:|
| 128 | −1.56 pp | [−6.25, +3.12] | +7.5 pp | [−12.5, +27.5] |
| 2,048 | +14.84 pp | [+10.94, +19.53] | +12.5 pp | [−2.5, +27.5] |
| 4,096 | +18.75 pp | [+14.84, +23.44] | +15.0 pp | [−2.5, +32.5] |

At 4,096, H1 improved 24 linked answers with no reversals. The separate layout had ten improvements and four reversals. It has fewer questions and different placement, cue and distance rules. Its interval crosses zero. The linked layout always places the older record in an earlier band of the document. Its results could reflect fixed locations, source order or cue recognition. A reader that has learned a general rule for revisions should survive matched changes to those features. A controlled address-order intervention can test one of these explanations.

All results are exploratory, seed 42. The linked panel has eight independent source documents with 16 questions apiece. The separate panel has 40 source documents with one revised value apiece. Each bootstrap resamples whole documents within language 10,000 times. The estimates do not measure training-seed uncertainty. No architectural winner follows from this single comparison.

## Reproduce the current series

Set the environment as for [the paired context analysis](../context_value/README.md). Use the private fourth-round root and pilot root. This reads only registered training-side development reports and the original development panel.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m revision_transfer --root "$ROUND_FOUR" --pilot "$PILOT" --through 8834 > replay.json
cmp replay.json revision_transfer/evidence/through-8834.json
python -BS revision_transfer/verify.py
python -BS revision_transfer/verify_summary.py
```

The private replay binds each source to its original update, sidecar and report digest. It never loads model weights. It rejects changed support counts per question, wrong label types, missing documents and mismatched identities. The reference checkpoints are verified separately by the training owner.

## Paired results at update 6,144

[Milestones through 6,144](evidence/through-6144.json) reproduce the three earlier measurements and add the same tasks after 3,221,225,472 training positions per reader.

| Reader | 16K NLL ↓ | Latest / 128 ↑ | Stale / 128 ↓ | Latest given both / 111 ↑ | Latest in separate prompts / 40 ↑ |
|---|---:|---:|---:|---:|---:|
| F1 | 4.2238 | 102 | 20 | 92 | 18 |
| F2 | 4.2069 | 101 | 21 | 91 | 19 |
| H1 | 4.4998 | 121 | 1 | 111 | 31 |
| H2 | 4.5951 | 121 | 1 | 111 | 29 |

H1 improved 20 linked replies relative to F2 with zero reversals, or +15.62 percentage points [11.72, 20.31]. On the separate prompts H1 improved 14 and regressed on two, or +30.0 points [12.5, 47.5]. This is the first retained milestone with both H1–F2 intervals entirely above zero. Both layouts continue to use the same seed and previously seen development cases. H1 did worse on language modeling by 0.29289 nats per target at 16K. Its 16K loss also exceeded its own 4K loss by 0.01279. Resolving revisions and using additional context in ordinary language modeling remain distinct goals.

The 4,096-step source fingerprint predates removal of a final blank line from the design file. Its original bytes remain pinned for all interventions. The verifier above reconstructs that source fingerprint, checks the current fingerprint and compares every earlier identity, measurement and raw evidence digest. No numerical field was replaced.

## End of 16K at update 8,834

After 4,631,290,880 training positions per reader, **H1 retained its advantage on changed records while F2 had the lowest mean ordinary-text loss**. The [revision series](evidence/through-8834.json) preserves the four earlier milestones. The [language comparison](evidence/language-8834.json) uses 236 documents with the same 256 target tokens at both context lengths.

| Reader | 4K NLL | 16K NLL | 4K − 16K NLL, 95% interval | Latest / 128 | Stale / 128 | Latest given both / 111 | Separate latest / 40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 | 4.01152 | 4.01690 | −0.00538 [−0.01312, +0.00309] | 100 | 22 | 90 | 20 |
| F2 | 4.00415 | 4.01030 | −0.00616 [−0.01388, +0.00239] | 100 | 22 | 90 | 18 |
| H1 | 4.19799 | 4.22118 | −0.02319 [−0.03245, −0.01336] | 121 | 1 | 111 | 32 |
| H2 | 4.25840 | 4.27492 | −0.01652 [−0.02544, −0.00681] | 120 | 2 | 110 | 33 |

Against F2, H1 gained 21 linked answers with zero reversals, or +16.41 percentage points [11.72, 21.88]. On the separate layout H1 gained 15 and lost one, or +35.0 points [20.0, 50.0]. All 21 linked gains came from questions where both versions were available. H1 paid 0.21087 more nats per target at 16K.

Extra history raised mean loss for every reader. Only the two hierarchical readers had intervals entirely below zero for the context benefit. F2's 16K advantage over F1 was 0.00659 nats [−0.00228, +0.01528]. Their ordering remains uncertain on both this panel and the [separate byte comparison](../shared_text/README.md#end-of-16k-training).

These are pointwise 95% intervals from 10,000 paired document resamples within language or domain at one training seed. The eight linked documents and 40 separate prompts are reused development cases. Fixed cue and page placement can affect the revision result. The evidence gives no basis to infer generalization beyond 16K.

The two `python -BS` commands above use only repository files. They verify fingerprints, prior results, shared checkpoint identities, accounting, effect arithmetic and interval bounds. Recomputing the bootstrap intervals requires the private document scores.
