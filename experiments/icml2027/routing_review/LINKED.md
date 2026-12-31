# Does getting the second page change the answer?

At step 2,048, the conditional lookup found both pages on 120/128 related questions in the linked development panel. **Neither flat model decoded a single complete correct related answer.** The correct tokens became more likely under teacher forcing. Those improvements disappeared almost entirely with the pointer disabled.

[Three-way F1](evidence/f1-linked.json) · [Three-way F2](evidence/f2-linked.json) · [Restored F1](evidence/f1-restored.json) · [Restored F2](evidence/f2-restored.json) · [F1 GPU check](evidence/f1-native.json) · [F2 GPU check](evidence/f2-native.json)

## Related questions

Each layout has four English and four Chinese documents with 16 questions per document. The same seed-42 checkpoints had seen 1,073,741,824 positions apiece. Original model weights, prompt boundaries, greedy decoding and two-page K/V budget stayed fixed. The three columns compare the trained 62-posting lexical policy, its reduced direct candidate set, and a conditional lookup spending the remaining 16 slots on a second query. Rows give nats per answer token. Lower is better. Difference means original minus conditional. The intervals use 10,000 paired whole-document resamples stratified by language.

| Model | Original | Direct 46 | Conditional | Difference [95% interval] |
|---|---:|---:|---:|---:|
| F1 | 7.9320 | 7.9226 | 4.4911 | +3.4409 [+2.9421, +4.0413] |
| F2 | 7.8966 | 7.8853 | 4.5834 | +3.3132 [+2.8431, +3.8716] |

* Both original and reduced direct routes found both required pages on zero questions. The conditional route's absolute increase was 93.75 percentage points [89.06, 98.44]. The first-token count moved from 6 to 7 on F1 and remained at 6 on F2. All six complete-answer counts remained zero.
* Disabling the pointer changed the original-minus-conditional loss difference to −0.0023 [−0.0079, +0.0033] on F1 and +0.0111 [+0.0076, +0.0147] on F2. The single training seed and eight source documents limit inference.
* Including the other three tasks gives 512 answers and 1,999 target tokens per model. All three routes preserved 124/128 exact spans and zero exact arithmetic replies on both models. F1 recovered 101/128 revisions with 21 stale responses. F2 recovered 100/128 with 22 stale responses. The unigram restoration variant retained all of these outcomes and the 120/128 paired hits. One math query reverted to its original address pair.

## Fidelity and follow-up

The [reconciliation](reconcile.py) matched every original first-token and complete-answer indicator to the GPU records on both readers. All 256 stale indicators matched as well. The largest absolute task-level mean discrepancy in causal NLL was under 0.00085 nats per token. The per-question numerical discrepancies remain visible in the aggregate files. This verifies the CPU control for the intervention. Wrong tokens and individual logits may still differ.

The [intermediate alignment study](../relay_alignment/DESIGN.md) changes how the trained pointer uses this same pair. The [crossed synthetic layout](../relay_transfer/DESIGN.md) probes how much any gains depend on the layout.

## Reproduce

First generate the [three-policy private responses](../one_index/README.md) and verify their receipt. Follow the [unigram replay](README.md) on that directory. Run the reconciliation separately on each arm.

```sh
python -B -m routing_review.reconcile --root "$ROUND_FOUR" --pilot "$PILOT" \
  --arm "$ARM" --expected "$PAYLOAD" --private "$RESPONSES" --receipt "$RECEIPT"
```
