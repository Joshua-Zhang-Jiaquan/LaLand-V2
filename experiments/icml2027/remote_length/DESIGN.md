# Can one sparse index improve prediction with matches more than 262,144 positions away?

Frozen on December 31, 2026, after the [two-length 131K baseline](../dual_history/README.md) and before the 131K primary measurement or any 262K or 524K results. The adaptive 131K rule beat each length separately in mean loss on a math-heavy training subset. It had no clear advantage over an equal blend. This is an additional analysis of the existing [paired final development archive](../remote_endpoint/DESIGN.md). Do not run a model, request another case, open sealed data, or run a standalone long-context test.

## Eligibility

Use the final successful F2 development replay only, after update 11,778 and 10 billion training positions. Reuse its six primary decisions, both additional probes, checkpoint and result commitments, original ordered 40 backgrounds (ten adjacent reciprocal pairs per language, English followed by Chinese), and the exact same 10,240 targets. Require the full independent replay checks on that original archive. Missing or failed eligibility means no result. Keep the original decisions and results unchanged.

## Comparison

For each recipient, use its recorded 262,144-token neural losses with the ordinary pointer as the primary neural base. Keep these scores identical for every sparse intervention. Repeat with the same checkpoint's intact full neural losses. The full history has 524,288 positions. Each buffer-only cache includes the last 266,240 positions, including the 4,096-position buffer and 256 scored targets. Include a second full cache using the reciprocal partner's first 258,048 positions and the same subsequent recipient tokens. The closest position exchanged is 265,985 before the first target. There is no constraint on the distance to a posting in the buffer control.

Keep the [one-lookup reader](../dual_history/__init__.py) unchanged. Use four visible IDs, four most recent postings and at most 16 tokens of exact extension. Rerank after cropping. Start both log ratios at zero and reset only at the start of the suffix. Compare the buffered posterior B, intact full posterior F, a per-token equal blend of B and F, and the running posterior over B and F. Repeat with the exchanged history. Require agreement on every posting with independent strict-prefix scans, verify identical buffered postings, and check the predictive product and causal weights against child loss trajectories at every step.

## Analyses

Compute per-target NLL of each reference minus the intact dynamic policy. Report differences against the neural base, B, F, equal blend and exchanged dynamic policy. Also report B minus F and exchanged full minus intact full. Include the number of changed successor distributions, active and correct remote matches, mean positive and maximum per-recipient loss increases over B for F and the dynamic rule. Count a posting as remote when its successor is in the exchanged segment. A change in a match length alone is insufficient to count a changed probability. Count first and later slots of each 32-token block separately in addition to the full suffix.

Use 10,000 paired bootstrap draws at seed 42, sampling ten reciprocal pairs per language with replacement. Use the same draws across analyses, preserving both directions. Report paired 95% intervals and language means. The primary claim of useful extra history requires positive lower bounds for gains against B and exchanged dynamic history on the 262K neural base. An adaptive advantage additionally requires positive lower bounds against F and the equal blend. No substitution of another width, subset or rule is allowed. Neither result establishes generalization, uninterrupted documents, a neural attention mechanism, service throughput or a scaling decision.
