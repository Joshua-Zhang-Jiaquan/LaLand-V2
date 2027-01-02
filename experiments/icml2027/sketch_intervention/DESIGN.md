# Does prediction feedback improve the search itself?

## Timing and scope

The [primary study](../sketch_trial/DESIGN.md) tests four separately fitted readers. It compares a fixed second request F and a feedback request R, each with 96 available postings and 40 final coefficients. It also compares L, which has only lexical lookup, and S, which adds a first semantic search. Preserve its seven comparisons and all thresholds. The protocol below is a secondary study fixed before fitting any of these heads or scoring any development text with them. The full contextual result, separate online training results and 75/25 transfer comparisons on the 64 documents are known.

Use the same trained F2 model, step 11,778, seed 42, 16,384 positions per document and the last 256 accepted targets. Run on the same 64 familiar development documents only after the training and validation records are frozen. Never fit a new head to a cropped history, a placebo or the evaluation labels. Do not select a policy with this study.

## Separate the key from its scoring weights

Each policy loads the same token probabilities and the same causal states. Compare the original second address F, the revised address R and a placebo P. Each address is scored with both the F and R coefficients. For instance RF uses the R address and F coefficients. L, S, FF and RR must recover the primary losses and hits exactly. Hold the embedding, first search, first-pass scores, address tables and token history fixed. Recompute features like recency and posting counts for the evidence that is actually retrieved. This intervention includes the effect of those features.

The first-stage prediction yields a revised 64-bit code. In each of the four second-search tables the effective address occupies 12 bits starting at offsets 8, 24, 40 or 56 modulo 64. Take the XOR mask of revised and original codes. Rotate the 12 mask bits within each table toward higher bit numbers by five places with wraparound, and apply this mask to the original code. The four unused groups of four bits keep the revised values. Thus P changes exactly the same number of address bits in each table as R. It preserves the table activation pattern and posting budget. It can hit different bucket occupancies. A rotation can leave an address unchanged relative to R. Count those cases. Use the original code when evaluating bit agreement. No access to the true outcome enters the rotation.

Record the number of changed 64-bit codes, effective keys, reached postings, candidate lists and correct tokens gained and lost. Count effective keys by prediction and by table. A code can change without affecting any second-search address. When no effective address changes, require bitwise-equal results across F, R and P at fixed coefficients. When postings are identical between F and R, require equal scores and target support at fixed coefficients.

## Change only the external history

Start a second empty index at position 12,288. Populate it from the last 4,096 accepted positions, still querying before each commit. At the first scored token this gives 3,840 past positions. At the last it gives 4,095. Keep the full neural pass, top scores, entropy, projection statistics, states, first and second coefficients, ordering and all other inputs fixed. Rebuild first occurrences, dictionary columns and counts in the cropped order. Read a previous token score only if available at the forecast. Never replace a 4K neural probability with one from a 16K neural pass. Every neural probability here is from the same full pass.

Call the four outputs L4, S4, F4 and R4 with their own coefficients. For attribution, assign each target to exactly one group. **Recent** means it has already appeared in the crop. **Early** means it appears in the older 12,288 positions and never in the available crop. **Unseen** means it appears nowhere in the accepted prefix. Early targets always have their last occurrence more than 3,840 tokens away. Some are within 4,096. Keep these fixed-cut groups separate from any rolling-distance result. Repeated words and changes in the frequency and recency features can explain gains. A result on early targets alone cannot demonstrate multi-step reasoning or precise recall with distractors.

## Contrasts and interpretation

Apply the [paired document procedure](../width_trial/DESIGN.md) to a new family of 13 loss contrasts. Use the same domain order and 20,000 stratified draws. Report pointwise and simultaneous intervals for all effects. Positive values denote lower loss for the subtracted outcome.

| Index | Contrast | Question |
|---:|---|---|
| 1–2 | FF − RF and FR − RR | Does R improve the address at both sets of weights? |
| 3–4 | PF − RF and PR − RR | Does feedback beat a matched perturbation? |
| 5–6 | FF − FR and RF − RR | What changes when only the scoring weights change? |
| 7–10 | L4 − L, S4 − S, F4 − FF and R4 − RR | Does each reader benefit from older external history? |
| 11 | (R4 − RR) − (F4 − FF) | Is older history more useful with feedback? |
| 12 | (R4 − RR) × early | What do early-only targets contribute to R’s total gain? |
| 13 | ((R4 − RR) − (F4 − FF)) × early | Do early-only targets contribute to feedback’s extra gain? |

The last two effects average over **every** target with zero assigned outside the subgroup. Also report the conditional descriptive results. Average the first two effects and the fifth and sixth separately. The two averages must add up to FF minus RR. This allocation shares the interaction equally. It does not identify a unique causal split.

For evidence that directed feedback improves the address at fixed coefficients require simultaneous lower bounds above zero for **all first four effects**. Require positive simultaneous lower bounds on effects 10 and 12 to attribute some of R's lookup benefit to the older-only group. The primary 0.002-nat rule still applies to any practical feedback claim. Report every test even if these checks fail. These comparisons cover one seed, one context width, and familiar development texts. They cannot establish accuracy at 262K or 524K, time or memory savings, or a need for a second internal F2 query.
