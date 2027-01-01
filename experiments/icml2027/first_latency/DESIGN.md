# Fixed-weight CPU time for the first read at 10B

Register before timing. Compare the same final seed-42 F2 parameters with
the native corrected reader (**L**, two queries) and
[first_read.score.as_single](../first_read/score.py) (**S**, one query).
Require the verified [step 11,778 boundary](../boundary_snapshot/evidence/F2-11778.json)
SHA-256 `e3b64b76268eebe4867c5109e8d5212e091ad61f9071829bb5876db4a9c54623`
and checkpoint `1b8ba7e38e901de706ecb6e195def900448269bbdb3c4d4db685cbd8920559a5`.
Use the authenticated historical CPU environment. Load one checkpoint,
share its storage, and run serially with batch one, one thread, FP32
parameters, inference mode and BF16 autocast without the parameter cache.

## Requests

Use the 16K development geometry with 16,128 visible IDs and time the first
eight predictions in the remaining 256 positions. No text or scoring panel
is used. Generate a prefix with Python Random(42), drawing IDs from
[16, 8192). Replace the last 16 with 0 through 15. For **repeat**, also put
that phrase on page two, zero based. For **absent**, leave page two intact.
In both cases force the original IDs at positions 48 through 55. Require
historical page choices [2,1006] and [1006,1005] respectively, with full
native copy support. Never supply a forced ID before its score and greedy
choice. Use fresh prefix state on every request.

Measure process CPU and elapsed nanoseconds. Use four contiguous phases.

1. Commit the complete prebuilt prefix using the native 4,096-ID segments.
2. Allocate a masked block and prepare one read-only proposal including
   native lexical lookup, neural query or queries and pointer addresses.
3. Recompute the 32-slot AR decoder, score one slot with the native copy
   mixture over all vocabulary IDs, take argmax and append the forced ID.
4. Repeat the previous step for the next seven slots using the same proposal.

Keep the eight score vectors for checks after timing. Exclude checkpoint
load and mapping, input generation and tensorization, collection of Python
garbage before each request, hooks, validation, hashing and final release.
There is no separate suffix overlay, external tokenizer, KV optimization,
unforced rollout or complete block writeback. The first slot bears proposal
cost only once. This measures the reference decoder at a short horizon.

## Controls and reporting

Warm each native path once on each fixture. Outside timing check both paths
against the original F2 with the explicit corresponding round count. Require
matching plan, ordered pages, pointer bias, full mixed score vectors and
greedy outputs. Meter these controls only. Require zero refiner calls in
prefill, one proposal, and one or two query projections as appropriate.
Require every timed result to match its warmup fingerprint. Preserve all
eight measured pairs in this order, with no filtering or adaptive repeats.

| Pass | First pair | Second pair |
|---|---|---|
| 1 | repeat LS | absent SL |
| 2 | absent LS | repeat SL |
| 3 | repeat SL | absent LS |
| 4 | absent SL | repeat LS |

The primary comparison is median paired **L/S process CPU time through
eight predictions including prefill** across all eight pairs. Above one
favors S. Report paired ratios and L minus S differences with median and
range for each clock, the four phases, time through first prediction,
and total. Also report total by fixture. The ranges describe repeated work
on two deterministic inputs on a shared host. They do not estimate population
uncertainty, deployment throughput, a GPU benefit or quality. No model
selection or training credit follows.
