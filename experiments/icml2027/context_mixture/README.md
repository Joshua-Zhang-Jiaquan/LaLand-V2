# Mixing context lengths with the same weights

## Step 11,778 at 10B positions

The predeclared [524K result](evidence/step-11778.json) was inconclusive. F2’s online mixture saved 0.01649 nats per target versus 4K [−0.01483, +0.04781] and 0.02904 versus full [−0.00228, +0.06036]. It beat 4K on only 11 of 40 histories. Omitting the three largest gains changed the mean versus 4K to −0.00086.

On the 256 ordinary documents the mixture saved 0.01402 versus 4K and 0.01285 versus 16K. The extra gain over F1’s improvement was 0.00007 [−0.00689, +0.00702]. Both views are evaluated and updated only after each observed token. These results do not measure a saving in compute.

## Sixth stop at 8.926B positions

The [latest 262K evidence](evidence/step-11650.json) shows the same split. On ordinary text the F2 mixture scored 3.67457 nats per token and improved over both fixed views. On the 40 packed histories it scored 4.46845 and beat 4K on 13 histories. Its mean gain over 4K was +0.00198 [−0.01022, +0.01418]. Removing the three largest gains changed the estimate to −0.00058. Neither panel showed a clear additional advantage for F2's second query over F1's single query. Each mixture consumes predictions at both lengths, so this result cannot establish serving efficiency.

The [development table](TABLES.md) compares a causal posterior over two context lengths with using either length alone. The [design](DESIGN.md) fixes the final 524K evaluation at step 11,778 as primary. Only originally scheduled development scores enter the analysis.

## First five stops

At step 11,514, F2 scored **3.68689** on the ordinary panel versus 3.70133 at 4K and 3.70007 at 16K. Gains were positive in all four domains. Its improvement over 4K was 0.01444 nats per target [0.00729, 0.02159], with 0.00954 left after removing the three largest improvements. The advantage over each fixed view cleared the simultaneous bounds at each of the first five stops. The panels repeat the same documents, so those five observations do not count as five independent trials.

On the constructed 262K panel, the mixture scored 4.53124 versus 4.53268 at 4K and 4.56001 at full width. The difference from 4K is uncertain at +0.00144 [−0.01080, +0.01368]. The rule beat 4K on 10 of 40 documents. Removing the top three gains leaves −0.00097. A positive mixture gain on a row is equivalent to a positive full-view gain on that row. The mixture likelihood lies between the two component likelihoods. The 10/40 count describes heterogeneity and gives no independent evidence for adaptive routing.

The bootstrap resamples packed rows within each domain. At 262K the [language scorer](../evaluation/development.py) uses the last 262,144 tokens of a packed 524,288-token row, while the [planted retrieval task](../../hl-block200/evaluate.py) edits the first 262,112. These are separate tasks on disjoint portions of each row. Neither the number of rows nor the number of repeated checkpoints identifies the number of independent source documents.

The gain of the mixture over 4K for F2 exceeded the corresponding gain for F1 by just 0.00025 [−0.00690, +0.00740] on ordinary text. The comparison provides no clear evidence that a second query improves this type of adaptation. Keep the single-query reader as a control.

## Use

For one suffix, instantiate [Predictor](__init__.py). Call `predict(short_log_probs, full_log_probs)` before accepting a token and `observe(short_nll, full_nll)` with that token's losses afterward. Each reader must condition on exactly the same accepted targets and its own fixed prefix. Inputs are finite normalized log probabilities. Reinitialize before the next suffix. The [single-path sampling identity](SAMPLING.md) has narrower conditions. Scoring observed text still requires both probabilities.

For an authenticated local checkout with existing four-reader development files, run from `experiments/icml2027` with its training import paths and NumPy 1.26.4.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s context_mixture/tests
python -B -m context_mixture --root "$ROUND_FOUR" --step 11514 | cmp - context_mixture/evidence/step-11514.json
python -BS context_mixture/audit.py --root "$ROUND_FOUR" --step 11514
python -BS context_mixture/table.py | cmp - context_mixture/TABLES.md
```

The first replay validates the complete [window analysis](../window_gain/DESIGN.md) and checks every row identity before applying the sequential likelihood identity. A separate scalar implementation uses 40-digit decimal arithmetic on whole sequence probabilities. The public table checks input commitments, source identities and summaries. It cannot reconstruct bootstrap intervals without the private development rows. No raw text, predictions or per-document losses are published.

## Explore checkpoints offline

Run `python -BS context_mixture/view.py > context-mixture.html` in the same directory. Open the file in a browser. The page contains the checked aggregates and works without JavaScript or network access. Choose a checkpoint to compare the two panels and expand the reader table for the full breakdown. The same horizontal scale spans all panels. The page always opens on the latest complete observation.

## How much room is left for choosing between fixed lengths?

For a single frozen reader, even a selector that saw the answers could do no better than taking the smaller whole-suffix loss on each row. Subtract that hindsight mean from the short mean. This bounds the improvement of choosing a fixed view once for the entire suffix, including any choice made from the prefix alone. It also bounds the improvement of the specified sequence mixture, whose likelihood is between the two component likelihoods. A model that changes its predictor within the suffix can exceed this limit.

| Step 11,514 · F2 | Maximum gain over 4K | Share of 4K loss | Mixture gain | Difference from hindsight |
|---|---:|---:|---:|---:|
| Ordinary 16K | 0.01664 | 0.450% | 0.01444 | 0.00220 |
| Constructed 262K | 0.00364 | 0.080% | 0.00144 | 0.00220 |

These are descriptive limits on [these rows](evidence/step-11514.json). The ordinary 16K and constructed 262K panels use different text. Neither percentage is a comparison with a matched training-cost baseline. Further improvements on these long histories will require better predictions from distant evidence or a finer decision than choosing a whole sequence.
