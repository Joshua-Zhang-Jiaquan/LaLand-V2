# Does reducing the decoder count help independently of linear decay?

The [earlier comparison](../aged_linear/TABLES.md) at step 11,394 found that at half state weight, correcting the decoder count reduced loss by 0.006574 nats per target. The state change at a fixed count cost 0.006182 nats per target. One comparison was missing. Keeping the full historical state while using the reduced count would tell us whether that count helps regardless of the state. The first three cells are known. Freeze the fourth and the analysis before inspecting it. This is an exploratory mechanism study.

## Four conditions

Use both existing seed-42 F2 snapshots at updates 10,882 and 11,394. Reuse only the same 36 reciprocal pairs from the [earlier training study](../aged_linear/DESIGN.md). At both steps these examples are still ahead in the training schedule. Keep the same absolute positions, unmodified local encoder, last page, two recent addresses, subtraction of actual exact-page contributions, two reader queries, eight scored blocks per recipient and pointer controls. No new training, independent long task, confirmation or test access.

Let N be the number of previous positions outside the exact page bank. The half state multiplies the two linear accumulators by one half after position 65,536 and before any later write. The reduced decoder count is N − 32,768. This is the effective background size for the half state. In the new cell it is deliberately smaller than the effective size. It changes the [decoder](../architecture/decoder.py) through the relative weight of linear and exact attention. The refiner consults only whether this count is positive.

| Cell | State retained | Decoder count | Observed before |
|---|---:|---:|---|
| F | Full | N | Yes |
| H | Half | N − 32,768 | Yes |
| X | Full | N − 32,768 | No |
| C | Half | N | Yes |

For each original and exchanged prefix, generate one clean carry per state rule. Pass the same prepared hidden inputs and exact bank to each pair of count conditions. Preserve both raw and aligned pointer losses. Require bitwise agreement on all common losses in the original private archives. Verify order, native page IDs and full recent-page controls as before. On the first English and math pair reconstruct both states and mutate future targets in X. New rows and any per-case measurements remain private.

## Paired inference

A symbol in the following expressions denotes NLL in nats per scored target on the intact input. Use the paired change from the earlier to the later value. Score all 18,432 targets for each condition. Use mean differences over all slots first, then show block starts and later slots. Bootstrap the same whole pairs within the same two domains, three English and 33 math pairs, using 10,000 shared draws with seed 42. Retain domains, signs and ties to tolerance 10⁻¹². No exclusions or threshold search.

The primary quantity at step 11,394 with copying enabled is

**(C − H) − (F − X) = (X − H) − (F − C).**

This is the extra benefit of reducing the count at half state compared with full state. Verify equality for every target. Require a strictly positive lower paired 95% limit for evidence in this direction. This tests an interaction, which alone cannot justify changing a model.

Two secondary questions at that same endpoint use strictly positive lower limits. Does reducing the count help an unchanged state (F − X)? Does half state beat full state at **both** counts (F − C and X − H)? Also report the exchange penalty for X and H and their paired difference, H penalty minus X penalty. Never treat either exchange effect as a gain over a shorter reader. Report all quantities at both checkpoints and the changes with and without the aligned pointer. These intervals describe one repeatedly inspected training panel and omit multiplicity and seed variation. Do not use them for selection.
