# Better novelty estimates can still hurt next-token prediction

[Protocol](DESIGN.md) · [Results](TABLES.md) · [State](STATE.md) · [Offline check](evidence.json) · [Original reader](../context_trial/README.md)

**Decision. Keep the two original probability distributions.** For contextual F2 a causal two-node update reduced loss on the 1,240 unseen targets from 8.20217 to 8.13264 nats. It increased mean loss over all 16,384 targets by **0.002259 nats**, simultaneous 95% interval [0.000865, 0.003654]. All four domain averages worsened. Seven greedy predictions became correct and two became incorrect, an uncertain net gain. Neither reader passed the gain threshold or the comparison with a static prior.

| Contextual reader | Predicted unseen | Loss on unseen | Overall loss | Top one |
|---|---:|---:|---:|---:|
| Original | 7.013% | 8.20217 | 2.64024 | 50.366% |
| Same prior on every step | 7.761% | 8.09760 | 2.64008 | 50.366% |
| Causal posterior | 7.563% | 8.13264 | 2.64250 | 50.397% |

The empirical unseen fraction was 7.568%. Matching that mean more closely still left the state assigning less probability to repeats. Measured in nats per **all** targets, unseen words gained 0.00526. Repeats lost 0.00752, including a loss of 0.00134 on distant-only repeats. The matched alternative reader lost 0.00105 nats overall under the same rule. Its interval included zero.

On the contextual reader, 2.25790 of 2.64024 nats came from choosing the word **inside** the group. Rescaling three totals leaves that conditional loss invariant. This limitation motivates [testing how the second read selects evidence](../sketch_trial/DESIGN.md). These findings apply to two frozen external readers on the same 64 development documents. They say little about a learned state inside the decoder or the trained Relay9 heads.

## Model and bound

At each observed prefix the reference assigns mass to listed candidates, other earlier words and never-seen words. The state first predicts listed versus the rest. On the second branch it also predicts unseen versus other seen. Each node averages seven odds multipliers using the posterior from earlier accepted tokens. The state resets at the start of each 256-token suffix and never observes a target before forecasting its distribution.

Conditioned on the accepted history, the product of the sequential forecasts equals the mixture of full-sequence likelihoods under fixed pairs of experts. The two unit multipliers together have prior mass one quarter. The learned tree therefore gives every supported prefix at least one quarter of the original probability. The largest possible excess loss over 256 steps is log(4)/256 = 0.005415 nats per target, assuming unchanged base probabilities on that same history. A small bound still permits a loss increase. The bound concerns supplied continuations and gives no guarantee for free generation.

An [independent implementation](evidence.py) enumerated all 49 fixed paths for every prefix. Across both readers and all five rules the largest absolute discrepancy from the online cumulative loss difference was below 2 × 10⁻¹⁴ nats over 32,768 scored prefixes. The result reproduced twice identically. Updating the two-node state adds **112 bytes** in persistent FP64 weights. Its Python adapter added 11.94 microseconds per position over the original adapter on this CPU for contextual F2. These timings exclude the base model and all evidence collection.

## Reproduction

The [compression adapter](groups.py) consumes a verified prediction and the exact grouped values used to produce it. It stores only three absolute masses, peaks and original tie priorities for prediction. Keep the observed group, base loss, original winning group and three hit flags separate. Verify the complete reader, target suffix and all 25 original methods before reduction. The private capture uses the [same archived scores](../relay_pair/README.md), includes the history partition and records one receipt per document. The [loader](collect.py) checks the input receipt digests and recreates each baseline loss and hit. Raw group probabilities, document-level outcomes, identifiers and trained weights remain private.

For local testing and replay of the public tables, use the experiment directory as the working directory.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s mass_feedback/tests -v
RESULT=95a26b87282d7bd7c7827db68142416fedc0cb1f3282b0b11c9bc09a90e00228
CLOCK=fdab6d5bb9d6f14d61bf53ac933b9e3cb219b3d96f46f94ed292087ed1b2bc48
python -B -m mass_feedback.table mass_feedback/result.json "$RESULT" \
  mass_feedback/timings.json "$CLOCK" | cmp - mass_feedback/TABLES.md
~~~

With authorized copies of the original predictions, development panel and private grouped observations, the additional commands reproduce the scored comparison and likelihood check. Each timing run measures five rotations and will give different clocks.

~~~bash
RECEIPT=4e4f4f7e4aca5d7b303177b6b319a23973e59261e5791fe7fd96f77b833403dc
python -B -m mass_feedback.collect "$FROZEN" "$PANEL" "$GROUPS_DIR" "$RECEIPT" \
  | cmp - mass_feedback/result.json
python -B -m mass_feedback.evidence "$FROZEN" "$PANEL" "$GROUPS_DIR" \
  mass_feedback/result.json "$RESULT" | cmp - mass_feedback/evidence.json
python -B -m mass_feedback.collect "$FROZEN" "$PANEL" "$GROUPS_DIR" "$RECEIPT" --clocks
~~~
