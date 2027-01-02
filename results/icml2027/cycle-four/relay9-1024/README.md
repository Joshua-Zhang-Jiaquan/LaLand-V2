# What does the second read improve?

[Training record](../../DAY-2027-01-02.md) · [Paired differences](TABLES.md) · [Aggregate](summary.json) · [Trajectory](trajectory.csv) · [Verification](../../../../experiments/icml2027/screen_ingest/README.md)

**Credit leads at step 1,024. The choice between Credit and Confidence is open.** Credit's second external read reduces loss from 2.724785 to 2.700578 nats per target. Its improvement of 0.024207 has a simultaneous 95% interval of [0.018229, 0.030185] across the twelve within-arm changes. The difference between Confidence and Credit is 0.003951 nats. Its simultaneous interval across all six pairs is [−0.000519, 0.008421]. All comparisons use the same 64 development texts.

![Loss and accuracy versus step for all four readers](trajectory.svg)

## What trained

Start with flat F2, seed 42, step 11,778. Each arm adds the same number of reader parameters, uses the same candidate selection rule and trains the backbone, pointer and reader jointly. Each update processes 24 ordinary sequences of 16,384 positions on eight H100s. The stream cycles through 50 packets of previously available training data. The 402,653,184 positions per arm count repeated presentations. This exploratory screen contributes no new qualifying staged training round.

| Reader | Evidence used for the corrections |
|---|---|
| Plain | Interactions between past and current similarities |
| Confidence | Approximate surprise for the same candidate in its past and present contexts |
| Follow | Earlier assignment mass on matching paths |
| Credit | Earlier observations and the gains on completed predictions |

The four designs vary the features supplied to two equal-size correction stages. Their training loss gives the native output weight 0.2, the first correction 0.1 and the second 0.7. The development panel sets the learning-rate reductions and informs checkpoint selection. Treat the analysis as exploratory throughout. The intervals describe document variation within a single look at one seed.

## What to retain

The Credit model's native loss rose by 0.016306 [0.004183, 0.028430] nats since initialization. Its final prediction improved over the contemporaneous native prediction by 0.795745 [0.593267, 0.998224]. Track these quantities separately. Training can move predictive work into the reader while the native pathway gets worse. Final accuracy is 50.696% on true prefixes. The separate offline contextual reader's reported 2.64024 nats remains a useful reference. A paired comparison to that reference is pending.

The [independent first-query experiment](../../../../experiments/icml2027/single_backoff/TABLES.md) removes an internal F2 query at fixed weights. Relay9's second read instead adjusts the vocabulary distribution after the neural computation. A gain from one cannot justify the cost of the other. These 16K results leave access to distant evidence, generation and generalization to fresh documents unresolved.

## Verification

The [release reader](../../../../experiments/icml2027/screen_ingest/README.md) checked the source manifest, starting checkpoint, panel, training history, suffixes, checkpoint decisions and samples. Two reductions yielded identical bytes for the tables, JSON and CSV. The [renderer](../../../../experiments/icml2027/screen_figure/README.md) derives the SVG directly from the CSV. Only aggregates are included. The final 128-update window had complete samples for all 32 H100s. Even the lowest per-device mean within each arm exceeded 90% busy time and 90% occupied memory. Busy time can include communication and occupied memory includes reserved space.

| Artifact | SHA-256 |
|---|---|
| Tables | `1b2410669d0216ceda31aeaa10c3c6c04f2a4b92ce6a5640c20ee475dbbf936e` |
| Summary | `36518dced1b9f5f19f24be4f93bb512751788dee7c8123829a3f50e7bf71226d` |
| Trajectory | `25677fc4de6bf11dfae099bfbaf1192fbb43934ac542bd7a3b666faefb2f1da6` |
| Figure | `80619beb9e1f31947494816767f13a0c8b38e8b62a74a1e76a345444ac0061f5` |
