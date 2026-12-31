# Does F2 use a continuous prefix more than 65,536 tokens away?

**31 December 2026, before drawing the 131K panel.** Test a fixed checkpoint with the reader unchanged. The [exposure census](../continuity/exposure.json) reports 44 and 45 ordinary rows in the 262K and 524K releases with a member reaching 131,072 prior tokens plus 256 continuation tokens. These 89 parents are an upper bound before exclusion. Positions in these releases are training data. They cannot be confirmation evidence.

## Assignment

Use only ordinary rows scheduled from step 11,395 onward. Require the registered training inventory, complete global updates and unmodified source digests. Exclude every parent or member family appearing in the [65K sample](../source_65/roster.json), comparing parent position and hash, member document ID, content digest and prefix digest. Reserve rows containing any member of length at least 262,144 for longer-context work. Require at least 131,328 tokens from one member. Use its last 131,072 tokens. The extra 256 tokens before that crop are never shown.

Within each domain order candidates by SHA-256 of the ASCII string `source131-42/start/row/member` with zero-based row and member indices and the 1-based packet start in decimal. Take the first unused member per parent, skipping prior identities and families. Form adjacent, reciprocal pairs inside each domain. Omit an unpaired final parent and report the counts. Use all resulting pairs. Lock the roster and check full row digests and uniqueness of crops and targets before scoring. Do not replace examples on any scoring outcome.

## Matched interventions

Use the registered seed-42 F2 checkpoint at step 10,882 when its 65K training stage and promotion checks pass. Repeat at 11,394 after the 131K stage under the same restrictions. Both checkpoints precede the selected training packets. Other training rows could contain overlapping text. These are development diagnostics. Never inspect a later checkpoint on this panel.

1. Score all 256 terminal targets with teacher forcing, as eight 32-position blocks. Compare the last 65,536 tokens alone with the unmodified 131,072-token input. Both lengths include the same scored targets.
2. Exchange exactly the first 65,280 tokens between paired parents, keeping 65,792 intact. The distance from the last exchanged token to the first scored target is 65,537. Each full input has a 256-token buffer before the local crop. This protects the flat writer's 255-token receptive field. Define benefit as the reduction in loss from using the original prefix.
3. In each full view, force the same ordered pair of sparse pages chosen by the short view for each block, shifted by 4,096 pages. Turn off direct pointer copying. Repeat with both global linear paths zeroed. Compare all decoder inputs and per-position losses when the linear paths are off. Require exact equality. Suppress mechanism claims if it fails, even with near-zero mean difference.
4. Retain full native results with the pointer on and off. Also disable the second query at fixed weights and check address equivalence to the full reader. Verify the one-round argument on the first pair in each domain. Neither intervention represents a retrained architecture.

## Estimands and limits

Report positive values for lower mean target NLL under the hypothesized treatment.

- Native length gain equals 65K loss minus 131K loss. Native identity gain equals donated 131K loss minus original 131K loss. Both are required for evidence that F2 benefits from the extra history. Primary endpoint is the end of 131K training. Report both checkpoints and the paired change without picking the better endpoint.
- Linear contribution equals the donated-minus-original difference with fixed short addresses and pointer disabled minus the difference with linear memory also disabled. This estimate requires an exact zero control. A nonzero result can reflect topic or implicit copying.
- Second-read benefit equals one-read loss minus two-read loss. Report full minus short benefit and full minus donated benefit, each with and without the pointer. Region, duplication and first-slot analyses are descriptive.

Average over both directions within each pair. Bootstrap complete pairs within each domain 10,000 times at seed 42. Give equal weight per parent. Use the same resamples across conditions and checkpoints. Report first slots, later slots, all slots and every represented domain. Disclose single-pair strata and missing domains. Include all targets. Separately count blocks without a previous complete 32-token match and without an 8-token cue followed by the exact first eight target tokens. This cannot establish reasoning or eliminate shorter copying.

Require strictly positive paired 95% lower bounds for **both** native gains before describing even sample-level support for a useful longer window. Retain uncertainty, effect sizes, overlap and zero-control failures. No multiple-comparison, training-seed, compute-matching or benchmark claims follow. A positive result at 131K would still leave the 262K and 524K targets open.
