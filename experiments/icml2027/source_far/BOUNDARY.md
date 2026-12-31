# A sparse page can carry information across the swap boundary

**Addendum, 31 December 2026.** A generated small-model fixture failed the originally expected zero control before running [this intervention](DESIGN.md) on the 110 scheduled training members. The original 49,152-token swap, threshold, contrasts and failure reporting stand. The added control below must be reported separately. The [main 65K study](../source_65/DESIGN.md) changes a larger prefix and never claimed to isolate the linear path.

## Mechanism

The flat reader has no hierarchical stack, but [the model](../cycle_two/model.py) inserts [one local mixer](../iterative/local.py) before projecting page keys and values. A stored token can represent up to **255 preceding tokens**. For the first 16 pages inside a retained suffix the token IDs can agree while the stored key and value tensors differ. With a 256-token buffer, the earliest selected token has all of its local predecessors on the retained side.

On the generated 8,192-position pair, the second example selected a page starting 96 tokens inside the retained 4,096. With the linear state disabled, swapping the preceding 4,096 changed all 32 losses on one block. The maximum difference was 0.000125408 nats, above the declared 0.00002 bound. The selected IDs remained equal and the selected key and value tensors changed. No threshold was relaxed.

## Added comparison

Keep the final **16,640** positions and exchange only the first 48,896 positions with the same donor. Select local addresses using exactly the same 16K crop as in the main intervention and translate by 3,072 pages. Preserve 4,096-position writer segments by joining the donated prefix to the 256 retained tokens before committing their mixed segment. Keep every reciprocal pair.

With the global path disabled, require bitwise equality of the complete decoder plan, global state, sparse keys, sparse values, validity mask, background count, pointer bank fields and target losses between the original and buffered cases. Verify that any discrepancy under the original unbuffered zero control is confined to blocks with at least one selected page starting fewer than 255 tokens from that boundary. Report the number of at-risk blocks, number of affected blocks and maximum difference for each control.

Repeat S minus Z, native and fixed-address identity effects and [single-read controls](FEEDBACK.md) on the buffered donor. Preserve sign conventions, thresholds, summary strata, paired draws and eligibility. Report both policies, even when both pass or both fail. A nonzero buffered control disqualifies an isolated-path interpretation. A successful check confirms the computation under this intervention. It cannot establish the usefulness of distant history by itself.
