# Can the two-query model keep its advantage when deployed with one read?

An exploratory follow-up to the [frozen interventions](../endpoint_correction/DESIGN.md).
Written after the first three final GPU endpoints and the 262K [architecture
comparison](../reader_interaction/DESIGN.md), during F2 CPU collection and before
examining the per-document intervention losses. One seed and development
data only. This has no role in selecting or promoting models.

## Why compare three paths?

Training with two queries can change every weight. Even if a second query
does little at inference, a two-query model might still perform well when
deployed with one read. Compare three paths on the **same CPU backend**.

| Code | Model trained | Queries used to predict |
| --- | --- | ---: |
| One | F1 | 1 |
| Live | F2 | 2 |
| Off | F2 | 1 |

Keep the direct copy head enabled for the main comparison. Off uses the
first predictive state and original pointer bias. Obtain both F2 paths from
the previously defined intervention archive. Score F1 in its native evaluation
path. Repeat separately for H1 and H2. Each pair trained at the same positions
and parameter count. Query count does not equal latency. There is a separate
[earlier CPU cost study](../read_time_131/README.md).

Use the final 10B checkpoints at step 11,778. Keep the same 256 ordinary
development sources across the readers with 64 in each of English, Chinese,
mathematics and QA. Score the final 256 tokens at 4K and 16K with a single CPU
thread under BF16 autocast. Verify every source and target identity and
replay the full intervention archive before combining it with the single-read
reader. Independently reconstruct the native single-query suffix scores on
the first source per domain and both crops. At those same eight audit points,
load the two-query parameters into the native one-query architecture without
updating weights. Require exact equality to Off with and without the pointer.

## Decision specified for F2 on 16K text

Let O, L and B denote the mean NLL of One, Live and Off. Evaluate both
conditions using paired document draws.

1. The 2.5th percentile of 100 × (O − B) / O must exceed zero.
2. The 97.5th percentile of 100 × (B − L) / L must be below **0.10%**.

The second requirement permits at most a small relative degradation. This
exploratory tolerance is one fifth of the 0.5% matched-cost research target.
It is a design choice. It does not relax that target. We use a Bonferroni
pair of one-sided bounds for these two questions, resampling whole documents
within each domain, 10,000 common draws with PCG64 seed 42. The resulting
nominal 95% statement is conditional on these models and documents.

Report all outcomes including failure. Give the full two-query training
contrast O − L, the equal-read contrast O − B, and the immediate contribution
B − L. The first is the sum of the last two on every row. Also compare
after disabling the copy head. For each contrast the extra effect of
extending the input is the 16K contrast minus the 4K contrast. Those estimates
and the H/L panel are descriptive. Any CPU to GPU drift is reported separately.

This study can establish an empirical prediction difference between these
weights under a common one-read computation. It cannot isolate the causal
mechanism during training, measure time saved, establish generalization,
or show a benefit beyond 16K. No extra training, standalone 524K task or
independent evaluation split is needed.
