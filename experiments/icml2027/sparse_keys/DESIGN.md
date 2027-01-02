# Can a second read spend precision where it helps?

[Event codes](../rate_archive/DESIGN.md) · [Earlier 40-byte result](../dot_code/README.md) · [Logical work](BUDGET.md)

## Hypothesis and scope

An earlier event can matter even when a coarse lookup points to the
right word. Its score competes with many similar events. The 40-byte
study showed that misrepresenting earlier dot products increased loss
relative to the full representation. Here we keep the event records
and vary **which bytes enter each query**. One linear projection of
the current query supplies directions for both stages. The first
read scores every earlier event using a short prefix of its code.
The second read adds the remaining terms only at selected addresses.

The primary path is **S**. The design was chosen while the earlier
160-byte study was in progress, before inspecting any of its
development losses or hits. Fit fidelity and the cost of a full scan
were known. Freeze this protocol and the code before any new path
is scored. Run the comparison regardless of which representation
leads the earlier study. Reuse makes this a development experiment.

Hold fixed the original flat F2 step 11,778 with both internal queries
at seed 42, its 4K neural history and the original 16K lexical input.
Use the same 64 ordinary histories, same candidate construction and
true prefixes as the [previous study](../rate_archive/README.md).
Score 256 supplied targets per history. Earlier keys and surprise are
closed before scoring. The measurements use neither a new head nor a
fitted decision rule. No controller, confirmation or test access.

## Representation and update

Reuse the exact frozen M book. Its 160 bytes are in decreasing order
of training variance. The first 80 bytes contain the 160 highest
variance projections at four bits each. The last 80 contain the
next 320 at two bits. Store each of the 12,288 earlier events with
one additional byte of write surprise. Every new path holds this
complete record. Recent scores and all opportunity estimates stay
fixed to the M procedure. Every earlier address remains in the
normalization, including an address skipped at the second stage.

For query q, old event i, byte b and byte table T, define

```
a(i, k) = q · mean + sum for b < k of T(q, b, code[i, b])
d(i, k) = FP32(a(i, k) / 640)
```

Use the same projected FP64 query, byte tables, unpacking and FP64
summation order as M. Round only the snapshot used for ranking and
the final normalized output. Accumulate further terms on the original
unrounded sum. Break rank ties by smaller earlier position. Choose
separately for each query. No score, neighbor or normalization from
a later query may enter an earlier decision.

**S** first computes d(i, 64) on every earlier event. Extend the
largest 2,048 scores to d(i, 160) and leave all others at d(i, 64).
The second score can fall. Do not clip, combine two probabilities,
or add the same terms twice. Perform one normalization using the
final scores and keep all original confidence and lexical paths.
These are updates of earlier address scores. The experiment cannot
isolate the benefit of F2's internal second query.

## Controls with matched input

| Path | Terms read for each earlier event |
|---|---|
| C | First 64 bytes everywhere |
| P | First 80 bytes everywhere |
| S | Extend C to 160 at its top 2,048 events |
| Stride | Extend C to 160 at zero-based positions 5, 11, 17 and onwards in steps of six |
| Recent | Extend C to 160 at the last 2,048 events |
| Rotate | Shift the positions selected by S by 6,144 modulo 12,288 and extend the keys at those positions |
| Cascade | Extend C to 80 at its top 4,608. Re-rank those by d(i, 80) and extend their top 1,536 to 160. |
| M | Full 160-byte read |
| H | Separate 80-byte code with 80 leading four-bit coordinates followed by 160 two-bit coordinates |

P, H and every selective read use 983,040 logical key bytes per query.
S uses 12,288 × 64 + 2,048 × 96. Cascade uses 12,288 × 64 + 4,608 × 16
+ 1,536 × 80. Stride and Recent can use a fixed mask without ranking.
Rotate pays for the same first ranking as S. S and its fixed-mask
controls use the same number of table entries and additions. P and H
need less table work. Only H is stored as an 80-byte key in this test.
No matching of logical byte counts implies matching of runtime, memory
traffic or energy.

Reuse RL, RA, R16, Q, C2, M and H from the event study. RL omits
earlier neural keys. RA uses full keys and global opportunity estimates.
Q is the main full-dot reference with local opportunity estimates and
one byte of surprise. C2 is the prior 40-byte key. Only R16 also
extends the neural window. Preserve the previous scores exactly.

## Checks before the panel

Require a successful full replay of the earlier rate study before
starting this panel. Authenticate its model, book, prompt and target
receipts and all seven prior paths. For every history, match the M
key and surprise bytes to the earlier archive digest. Never read
unselected tail bytes for a lookup. The complete M score may be used
as an oracle only outside the forecast. Check byte access on generated
arrays, including tied scores and query batches spanning 32.

On the first ordinary history compare every output dot against the
three matched prefixes of M at 64, 80 and 160 bytes. Independently
compute ranks with explicit position ties and membership masks.
Require every selected and unselected dot to equal the corresponding
prefix score. Verify exact local outputs and code bytes. Count
selection sizes per query. The selected second set of Cascade must
be a subset of the first.

Repeat the seven [earlier suffix edits](../rate_archive/DESIGN.md) at
offsets 0, 15, 16, 31, 32, 123 and 255. Require identical supports and
discrete choices and at most 0.00002 absolute error in log probabilities
through the prediction at the changed position. Replay every case
twice and reject inconsistent scores, decisions or provenance. Exclude
process times from equality checks.

## Decision family

Use the same 20,000 PCG64 draws with seed 177313, sampling 16 whole
histories with replacement inside each of four domains. Report one
joint 95% family over the following eighteen contrasts by the
[established procedure](../width_trial/DESIGN.md). Independently
reconcile the intervals. Positive differences in nats favor the right
path. Also report greedy corrections and regressions, history wins
and the same retrospective group contributions.

| Row | Left | Right | Question |
|---:|---|---|---|
| 1 | C | S | Improvement from the extra terms |
| 2 | P | S | Improvement over a common prefix of the same average length |
| 3 | H | S | Improvement over a shorter stored code |
| 4 | Stride | S | Query selection versus fixed spacing |
| 5 | Recent | S | Query selection versus recency |
| 6 | Rotate | S | Does the selection align with the query? |
| 7 | S | M | Loss from skipping half the full read |
| 8 | S | Q | Loss versus full older products |
| 9 | S | RA | Difference to global opportunity estimates |
| 10 | RL | S | Gain over omitting older keys |
| 11 | C2 | S | Gain over the 40-byte code |
| 12 | S | R16 | Gap to the full input |
| 13 | Cascade | S | Three stages versus two |
| 14 | M | Q | Full M gap |
| 15 | H | Q | Short code gap |
| 16 | C | P | Additional prefix terms |
| 17 | P | M | Remaining coordinates |
| 18 | Stride | Cascade | Staged ranking versus fixed spacing |

For each of rows 1–6 require a strictly positive simultaneous lower
bound. In addition require row 1 to reach a mean gain of 0.005 nats
and rows 2, 3 and 4 to reach 0.002 each. Require row 7's simultaneous
upper bound below 0.010 and row 8's below 0.020. Use unrounded values.
Zero bootstrap variation cannot pass a criterion. The thresholds
reserve half the earlier full-dot tolerance for skipping terms and
require a measurable advantage over simpler allocations.

Only the primary S can qualify for follow-up timing here. Require
all criteria together. Cascade and other diagnostics cannot replace
it. Failure leaves open other uses of query-dependent refinement.
Even success would cover fixed earlier keys and a supplied suffix.
The method still scans every earlier event, so it does not establish
bounded memory or total work linear in the length of a generated
stream. No results on this panel establish recall beyond 262K.
