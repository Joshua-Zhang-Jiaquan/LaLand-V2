# Does a direct singleton fallback execute as scored?

This is a **conditional implementation check**. The [answer study](../../../results/icml2027/screens/DIRECT-MATCH.md) selected complete parent outcomes on an existing development panel. The [original decision](../direct_match/DESIGN.md) remains fixed. Implementing and testing the reader on generated inputs can proceed now. Run the S17 execution check only after two complete matched text evaluations agree, the answer and text components both pass, and the parent digests are frozen. A panel-specific upper bound alone cannot open this check.

## One bank

1. Commit a clean prefix once. Use the [joint search](../route_switch/runtime.py) once and keep both proposed pairs. The signature decision selects either the protected or lexical route before any query K/V gather. Preserve its selected route in every case.
2. On protected acceptance use its original half-strength ID mixture. On a decline evaluate the fixed [singleton rule](../direct_match/guard.py) on lexical pages. Reuse the existing visible IDs and original pointer output if the pairs agree. Otherwise read only the different lexical companion for this decision. Reuse the protected first page. No second index search or second neural bank.
3. Before a new lexical pointer call, a necessary test may reject a pair without any five consecutive matching IDs that leave room for four source IDs on the same historical page. Check all 12 possible visible starts and eight possible source starts per page. Four distinct matched bigrams require at least five consecutive tokens. A longer valid match contains a valid five-token prefix. Every skipped pointer must give the same final decision and probe count as the independent full check. Record structural tests, skips, pointer reuse and actual additional pointer calls separately. Do not alter any mixture probabilities.
4. Keep route choice and mixture activation as separate flags. A decline followed by a singleton match must mix the lexical mass and preserve both lexical neural pages. Verify the IDs against the actual selected bank, including selector abstention on its companion and every masked source slot. No probability mass may move to padding. Do not use the offline full-prefix recount in the live path. Count actual distinct frequency probes by the guard independently of search.

## Frozen comparison

Use the same 32 linked documents with 16 questions per document and 40 single-key cases with six views each. Preserve the original question order, clean intervening commitments, generation seeds, CPU BF16 autocast and four reveals. No inputs from the held-out splits. Run the real model once per query with all decisions fixed before accessing the target. Verify the first ID and completed answer against the appropriate authenticated parent indicators. Compare first-position and mean causal answer losses at the same positions, including the teacher-forced calls needed after generation.

Require all 752 decision, frequency-count, pair and correctness comparisons to agree. Require finite losses and maximum absolute discrepancies at most 0.00001 nats, exactly one bank per query, 32 generated positions and four reveals. Repeat the sealed aggregate review and independently reconcile all public margins. Preserve every mismatch. The original records support correctness indicators on errors, not equality of the error strings. Re-executing queries on the same sample cannot establish generalization or a faster wall clock.

## Work accounting

The two proposed pairs agree on 423 of 578 joint declines. Before any structural skips, reuse can reduce extra pointer requests from 578 to 155. Check this bound and the 1,709 additional frequency probes against the [existing action inventory](../../../results/icml2027/screens/direct-match-generation.json). Count any additional raw-ID reads, the protected decision costs and neural K/V work. These are logical costs. CPU diagnostic counts do not determine accelerator serving cost.

Use generated tests for both mixture choices, companion reuse, impossible placements, near rivals, suffixes with mixed activation and clean-prefix isolation. The primary conclusion here concerns only the execution of generated answers on the development panel. Serving and fresh-layout tests remain separate. No changes to the active training protocol or hardware permissions.
