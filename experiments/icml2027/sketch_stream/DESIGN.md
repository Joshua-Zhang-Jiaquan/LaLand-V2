# What work remains with one shared index?

[Quality protocol](../sketch_local/DESIGN.md) · [Reference implementation](../sketch_local/README.md) · [Storage argument](../sketch_shared/README.md)

This is a supplementary cost and correctness check for the short neural
reader with longer lexical lookup, denoted GR. Freeze it before fitting
the bounded heads. The older CPU timings for calibrated copy and the
query-count comparison are known. The crossed dense history experiment
has started, with no aggregate at registration. Keep the original bounded
quality, address intervention and CPU timing rules unchanged.

## Reference and sequencing

Finish, authenticate and freeze the four heads and all training-validation
results. Freeze the primary 16K bounded evaluation with its own replay
before reducing any short-input result. Require complete offline GR scores
before measuring this implementation. Use only the original 64 development
documents and the short F2 captures from the [crossed experiment](../crossed_capture/README.md).
The 12,288 older IDs are available at request entry. There are no older
neural keys. The last 3,840 prompt states and 256 query states are
pre-emission states. Only the last 256 words are scored.

For each of the 64 documents run with retained steps and verify against
the unmodified offline reference. Require exact IDs, offsets, causal
posting coordinates and counts, candidate features, both query codes,
representative positions, rankings, hit indicators and clipping decisions.
Enforce the [audit tolerances](audit.py) for continuous values. Reconcile
with the saved offline scores, including the same accepted suffix and the
same native probabilities. If any check fails, disclose the failure and
withhold a cost interpretation. A fixed-size memory layout can still be
described separately.

## Timed part

Use the first 16 documents in their original order, four per domain, after
those checks. Compile and warm on generated data in each new process.
Use one numerical CPU thread. Start with empty structures. Measure one
`replay(..., retain=False)` per document, with synchronous phase marks.
Take process CPU, thread CPU and wall nanoseconds at entry, each mark and
return. Include the complete request, including trace setup, all 3,840
prompt projections, old ID ingestion, every query, score and acceptance,
and recording and release. Include return bookkeeping and reconcile the
sum of all phases to each outer clock. The callback overhead is charged.
Validate the exact phase sequence and report zero-duration marks.

Post-timing, check the result arrays and work counts against that document's
retained-step run. Save only a complete checked request with its source and
implementation digests in private storage. If interrupted, log the boundary,
authenticate the complete prefix, repeat warm-up and continue at the first
unrecorded request. Partial work contributes no observation. Never repeat
a complete timed request or select by speed.

Report sum, mean and median per request on each clock, phase totals, calls,
and explicit index, resolver, supplied dictionary and temporary storage
boundaries. Report the prefill and serial parts separately. The initial
index allocation is not a measurement of the entire process. This is a
single implementation on precomputed inputs. Do not divide these times by
earlier, unpaired clocks. They exclude the neural reader, native projection
and the full-vocabulary top list. A service timing comparison must include
that work in every measured path and verify its own controls.
