# Does short-key backoff transfer to ordinary shared text?

Registered January 1, 2027 before replay. Earlier packed
[short-key](../backoff_state/DESIGN.md) results suggested a benefit
without resolving any advantage from distant keys. We test transfer of
the unchanged rule to the [same 16 ordinary development texts](../shared_stages/DESIGN.md)
previously used to compare these readers. No document selection, fitting,
model call, sealed split or checkpoint decision.

## Frozen inputs and intervention

Require byte-for-byte reconstruction of shared_stages/evidence/all-11778.json,
SHA-256 1eaeb09b2c068bca45969dbf35ac027b2365cfa9815f042bdcce620632c18e6e.
Use the authenticated native likelihoods for F1, F2, H1 and H2 at seed 42
after 10B training positions, plus the same Qwen3.5-4B reference. Replay
old controls and pointer ablations for authentication. The new analysis
uses only native predictions with their original pointers. Each reader
sees the same 3,840 IDs before 256 accepted targets. No longer context
enters the index. Use the original four documents per domain, 15,312
UTF-8 target bytes in total. Apply the following sequence to every reader.

1. Keep the native and original online predictions. On a four-ID match
   the online expert mixes native with the half-copy policy using the
   causal posterior. The four newest postings compete by left match
   length capped at 16. Winning positions vote equally.
2. Apply [source tracking](../copy_path/DESIGN.md) on top of online
   using those same postings, entry 1/32 and survival 15/16. Keep
   its equal sequence mixture with online. Call this keyed prediction B.
3. Only when there is no four-ID posting, inspect the four newest
   observed successors per key length 1, 2 and 3. Each occupied length
   predicts (31 B + empirical)/32, counting duplicates. Otherwise use B.
   Start with prior (1/2, 1/6, 1/6, 1/6) on B and these three channels.
   Compare adaptive posterior updates against the same prior at every
   token. Never feed a changed forecast back into B.

Reset all states once per document, forecast before each observation,
then update from the accepted ID. Check both indexes against visible-prefix
scans and scores against independent likelihood products. At every prefix,
the adaptive joint likelihood contains half the product of B's conditional
probabilities, bounding excess cumulative NLL over B by log(2) nats.
Check this separately for every reader and all 256 prefixes of each text.
The fixed prior has no such bound. Verify reset and future mutation on
generated examples.

## Estimand and limits

Positive primary gain means keyed minus adaptive loss. Sum bits divided by
total target bytes within each domain, then average the four ratios equally.
Use all 4,096 targets, including misses and abstentions. As in shared_stages,
draw four whole documents with replacement per domain in 10,000 shared
replicates using PCG64(42), recomputing denominators. Report paired 2.5th
and 97.5th percentiles and one common simultaneous 95% radius equal to the
95th percentile of the largest absolute centered error across the five
primary gains per draw. Use linear quantiles. Require a strictly positive
simultaneous lower bound for each claimed gain, a strictly negative upper
bound for harm, and all five positive lower bounds for general transfer
within this panel. Otherwise classify the remaining readers as unresolved.

Report descriptively the online minus keyed and fixed minus adaptive
contrasts, all policy levels, F2 minus Qwen gaps and change in gap, signs
by document, domain gains and leave-one-out sensitivity. Count logical
queries, posting candidates and correct support on the shared text once,
plus per-reader token wins, losses and excess losses. Counts omit sorting,
model computation and validation scans. They establish neither latency nor
memory savings. The repeated development panel, tiny domain samples and
single student seed limit inference. This 4K comparison cannot establish
a long-context effect, learned attention gain or independent benchmark win.
