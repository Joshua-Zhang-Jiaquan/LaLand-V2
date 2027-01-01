# Can the 4K reader use a 524K continuation index?

Freeze this extension on January 1, 2027, while step 11,650's [smaller comparison](../short_reader_262/DESIGN.md) is being captured. The already known 262K development scores favor the short view on average. The full 524K results and results for the smaller sparse intervention have yet to be measured in full. Use the final constructed development panel once, with no change to training or promotion. The earlier standalone 524K test stays stopped.

## Evidence and operating point

Require the successful [matched F2 endpoint](../remote_endpoint/DESIGN.md) at update 11,778 with seed 42 and 10 billion positions. Verify its checkpoint, initial hardware review and five primary decisions, two probes, both boundary commitments, replay receipt and aggregate. Read exactly its 40 packed development histories and 256 targets per history. Keep adjacent reciprocal pairs within English and Chinese. Never substitute other examples, start a GPU job, or access confirmation or test data.

Reuse the recipient's intact 524,288-position CPU BF16 neural scores from that replay with both queries and the copy head enabled. Evaluate only the last 4,096 positions again with the same historical reader on one CPU thread. Check future-label mutations on each member of the first pair in each language, and require the existing full-path audit. Compare both native predictions to their corresponding GPU development logs for implementation discrepancies only. The long and short writers process 524,032 and 3,840 prompt tokens respectively before scoring the same 256 targets. Their length ratio of 136.47 excludes lookup work and all decoding. A full sparse index still consumes the whole input. Actual latency and peak memory need separate measurement.

## Predeclared comparisons

Use the [same continuation rule](../short_reader_262/index.py) on each fixed neural trajectory with the original initialization and scoring order. Independently reconstruct each posting and posterior on visible prefixes. Keep five predictions per neural view. In addition to native scores, use a 4,096-token local index, a 266,240-token buffer, all 524,288 positions, and a full index with the first 258,048 positions replaced by the partner's prefix. These lengths include the targets. The exchange preserves the recipient's 4,096-token guard before the last 262,144 tokens. The nearest replaced successor is 265,985 positions before the first target. Only sparse observations change.

The primary candidate is the 4K neural reader with the intact full index. Report control NLL minus candidate NLL in nats per target for the following controls, in order.

1. Full neural reader without the added continuation index.
2. Full neural reader with the same intact full index.
3. 4K neural reader with the local index.
4. 4K neural reader with the buffer index.
5. 4K neural reader with the exchanged index.

Reuse the original [five-contrast analysis](../short_reader_262/__init__.py). Resample 10 reciprocal pairs per language with replacement for 10,000 common draws using PCG64 seed 42. Report percentile intervals and a simultaneous band given by the 95th percentile of the maximum absolute centered error across the five contrasts. Use the full 256 targets for decisions. Require strictly positive lower simultaneous bounds on both 4 and 5 for useful information beyond 262K and on all five for a joint advantage. Report the same summaries for first and later block positions as diagnostics. Include means by language, signs and medians across pairs, sensitivity to removing the three largest positive pair effects, changes in successor probabilities, remote winners and target matches.

Publish only aggregate statistics and digests after replay. Failure of eligibility or a check yields no result. This development analysis cannot establish a generalization advantage, a learned dependence of the neural state, continuous-document understanding, hardware speedup or eligibility to scale.
