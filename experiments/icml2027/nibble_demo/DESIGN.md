# Does FP32 scoring change which words the reader predicts?

[Generated prototype](README.md) · [Original M quality](../rate_archive/README.md) · [Previous clock](../rate_kernel/INCIDENT.md)

The original M score loop was slow on the shared CPU. Its timing
comparison stopped when dense Q differed across query shapes. That
decision remains closed. The new operation changes summation order and
precision. It cannot inherit M's quality or be used as a bit-exact
replacement. A generated example reverses a strict two-key ranking
with an error of only 2⁻³⁴. Another moves a score near 2.47 by more
than 0.000002. See the [independent tests](tests/test_numeric_audit.py).

## Frozen development comparison

Keep F2 step 11,778, the 4K neural input, 16K lexical history, the
64 original development histories and all stored codes, confidence,
profiles, opportunity estimates, feature calculation and final
contextual reranking from the [rate study](../rate_archive/DESIGN.md).
Use the same 256 supplied targets and two auxiliary query rows per
history. No model training, new history or sealed access. The study
operates on the training-fitted M book, never a new fit. Verify both
the code identity and the book before any replay.

Four paths share the original FP64 projection routine.

| Path | Input to a call | Following operation |
|---|---|---|
| M | All 258 | Original M byte tables and FP64 accumulation |
| R | One row, repeated 258 times | Same original function, called independently |
| B | All 258 | Decode 512 earlier states at a time and multiply in FP32 |
| S | One row, repeated 258 times | FP32 four-bit lookup with four partial sums |

Here one row means each of the 258 different query rows in order.
Repacking changes only storage order. Require the original key bytes
back after undoing the transposition. Run every resulting earlier score
matrix through the same original reader. M must recover its earlier
losses and correctness exactly. The 16K lexical prefixes and local
scores stay fixed. A one-row earlier lookup does not imply that other
operations have been converted to online decoding.

The two main comparisons are B against M and S against R. Report R
against M and S against B as cross-shape diagnostics. Require shape
and implementation repeatability. Do not equate a different answer
on another input shape with random drift on one shape.

## What to measure

1. For every comparison use 64 × 258 × 12,288 earlier products.
   Report the maximum and mean absolute difference, count beyond
   0.000002 and any change of the winning event. Break ties by earlier
   address. Separate changes on true ties from strict demotions.
   Check that lost reference margin never exceeds twice the maximum
   change within that row. A reference margin larger than this
   already certifies a stable winner.
2. Compare 16,384 final word distributions after identical evidence
   processing. Require an identical inventory of previously observed
   words. Report changes to the 62 proposed slots, their unordered
   sets and the final greedy word. Measure total variation on all
   seen words plus a single bin for unseen mass. This is a coarsening
   of the full law. Report drift of the unseen correction parameters
   separately. Check that the corrected unseen winner is unchanged.
   Publish maximum absolute target loss change, mean signed change,
   and both gains and losses of correct answers.
3. Replay the original seven prefix edits on history zero. Check
   equality of the discrete forecasts through each intervened position
   against the corresponding unedited **same** implementation.
   Compare positive masses in log space and verify their supports. Use
   the original 0.00002 limit for this prefix test. These are safety
   checks and supply no additional histories.

Use two independently executed replays with identical input and source
pins. Publish only aggregates. This is a numerical comparison on
familiar material. It cannot establish language improvement.

## Decision before any new clock

For each main comparison separately require all of the following.

* Maximum absolute score error at most 0.000002.
* No earlier-event winner changes, including choices on exact ties.
* Identical candidate sets, unseen winner, final greedy word and hit
  vector. A changed permutation of identical candidate sets is reported.
* Maximum coarsened total variation at most 0.00001 and maximum
  absolute scored-token loss change at most 0.00002.

Passing both sets of checks would permit a new comparison of this
score operation alone using the same eight histories as the previous
clock. Otherwise leave this implementation's trained-input clock
closed. No larger timing, serving, GPU or scaling decision follows.
