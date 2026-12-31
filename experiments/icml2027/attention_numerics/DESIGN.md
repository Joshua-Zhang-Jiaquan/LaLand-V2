# Why did one BF16 greedy choice change?

The [matched decoder study](../incremental_time/TABLES.md) on F2 found 58 changed logit vectors and one changed greedy ID among 64 full-context decisions without exact lexical matches. In a small synthetic FP32 test, fixing both attention axes recovered the native current-row attention output for fixed projected inputs. Neither observation shows where the trained discrepancy begins. Freeze these diagnostics before running the new paths with trained weights.

Use the pinned step 11,394 F2, one CPU thread, inference mode and BF16 autocast with parameter caching disabled. Use the full 130,816-token prefill, two queries and 64 forced decisions from the same generated repeat and no-match fixtures. Make no other input selection. Keep all decisions, numerical discrepancies and failures. Use no training text, benchmark items, held-out samples, GPU jobs or worker changes.

Compare five paths at identical acceptance order. The original body recomputes all 32 positions, including the shifted visible prefix. The incremental paths compute projections and feed-forward layers once per new slot.

1. Original full decoder.
2. Variable query rows and variable key width in the incremental decoder.
3. Restore only the key axis to 80 slots, masking unavailable positions.
4. Restore only the query axis to 32 local rows.
5. Restore both axes inside the attention calculation.

Reproduce the earlier native and incremental decision records and paired numerical summaries at full context before interpreting new arms. Record the first unequal current-row fingerprint in each step, in execution order through the input and output of every QKV, output, gate and down projection. Give the number of differing steps by operation and layer. An output-projection input discrepancy with agreeing QKV projections is consistent with an attention discrepancy, but a prior position's cached values can affect later positions. A difference on input to the first layer precedes its attention calculation. Do not describe a first divergence as a unique causal explanation.

For each incremental variant and fixture report exact vector discrepancies, posterior and greedy changes against the full decoder. Any change rules out exact numerical parity on the observed fields. Keep the two fixtures and work counts separate. The maximum absolute difference, support changes and posterior total variation matter even when greedy IDs agree. Report the full cost of padding in terms of attention row and column shapes. These instrumented runs provide no timing or language-quality estimate.
