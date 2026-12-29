# Can frequency change the distribution while preserving copy decisions?

[The direct adjustment](../prefix_counts/README.md) reduced lexical loss and damaged related-key answers. This follow-up asks how much of that loss effect survives a constraint on the existing copy decision. The prior negative result stands. Freeze this protocol before opening either new packet for this study.

## One new rule

Use the [same protected pair, fallback, four active slots, FP32 tie handling and per-page mass](../prefix_counts/DESIGN.md). For each block compute the original proposed ID or abstention separately for each of the four slots. Apply the fixed inverse-count adjustment with θ = −1. Where the proposed ID or abstention changes, restore **both pages** of that slot from the original weights, exactly. Leave the other slots at their adjusted weights. Pool duplicate IDs, detect ties between distinct IDs, and use the original fallback threshold throughout. Never use a target, answer width, label, task, lookup decision or future block to choose a distribution.

This keeps the standalone reader's four proposals identical by construction. It also fixes the decision of the existing signature lookup, which uses only the unchanged support features and completeness of the proposed tuple. Require per-question equality, including rejects. It does **not** fix the top of a neural mixture, its confidence, or a diffusion reveal order. Identical recovery under this constraint is an implementation check. It cannot establish a neural benefit.

## Training packets and controls

Use these two 16,384-position training packets from the [approved inventory](../../../results/hl-block200/inventory.json). Refuse a different release, split, tokenizer or counts. Check that both packets and the three [earlier roles](../signature_gate/DESIGN.md) have disjoint packed-row hashes, document IDs, source hashes and prefix identities before scoring. These are training data. Do not use development, confirmation or benchmark examples.

| Packet | Release SHA-256 | Answer tokens | Ordinary and linked PCG64 seeds |
|---|---|---:|---|
| part-07681 | `a8929074926bb59201a87b18c238fb43c882bd31868159f889772112fe00b988` | 64,234 | 26001, 26002 |
| part-08193 | `d71db50193293f4deec5b9a62ab023bc5f8abefc16dc0d2fc4ccc6a36a590e6c` | 64,286 | 26003, 26004 |

Keep the fitted selector and signature lookup frozen. Use the original reader, raw inverse counts, guarded inverse counts and **guarded shuffled inverse counts**. This time force θ = −1 on the shuffle, since fitting the control in the earlier experiment selected zero. Randomize only the assignment of external counts across distinct retained IDs, once per block in first occurrence order with duplicates sharing the assignment. Keep the fallback fixed. Include a fallback-only ordinary loss. No fitting, exponent changes or packet replacement.

## Outcomes and decision

* For each packet score the last eight blocks of every ordinary packed row. Report mean lexical NLL in nats for all 786,432 suffix tokens, 98,304 active positions and 688,128 inactive positions. Require exact equality of inactive losses. Count reversions for the real and shuffled rules. Summarize loss differences on all positions by paired row, with wins and losses. Report the direct adjustment separately as a diagnostic.
* The two primary comparisons per packet subtract the original and the guarded shuffle respectively from guarded real counts. Use 10,000 aligned whole-row bootstrap draws, PCG64 seed 25094 and linear 2.5% and 97.5% quantiles as in the prior study. Calculate each packet separately. These intervals measure row variation within a packet. The four directional checks form one exploratory requirement.
* Check all 16,384 linked questions per packet. Count ungated exact answers, accepted correct and wrong, complete proposals, gains and losses against the original. Report first questions and each task separately. Verify both guarded paths preserve all four proposals, lookup decisions and outcomes individually. Record reversion counts including slots beyond a short target without conditioning on its width.
* Only consider a separate frozen neural development experiment if **all four upper bounds are negative**, every equality and source check succeeds, and two separate full replays match byte for byte. Independently recheck losses and intervals. Publish aggregate evidence including failures. No change to the 38-arm screen, promotion, locked evaluations, training or scheduler.
