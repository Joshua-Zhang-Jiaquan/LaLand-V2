# Frozen P2 transfer capture

This generated CPU diagnostic asks whether the same fixed neural readouts
can transfer to the two namespaces from [the collision study](../pair_kernel/DESIGN.md).
Both namespaces have already been studied. Neither provides independent
confirmation, training credit or evidence for a language benchmark.

## Commitments

Reproduce only the teacher-free plain P2 from [the original capture](../frozen_pairs/README.md).
Require private fit witness SHA-256
`0acc0cd1cf34889f40eebfc0f6b2df784bb34a27bb6b392b44fa47d75a951049`,
all 192 original updates and the exact initialization and final signatures.
Strictly restore a second frozen instance and check the nonpersistent buffers.
Transfer data must never update this model, the [eight heads](../neural_pairs/DESIGN.md)
or their whitening and normalization parameters.

Generate both namespaces with the unchanged `pair_kernel.layout.transfer`.
Authenticate all ten ordered inventories against `pair_kernel/result.json`
with SHA-256 `8f9b4aa4825fa504660d7dae602214da0f1f50b09d654ae43011169ca4e8f251`.
Each view has 12 layouts with four queries on the same four archives.
Use every row in canonical order from outermost to innermost dimension.

| Axis | Order |
|---|---|
| Namespace | reused, replica |
| Layout | 0 through 11 |
| View | fresh, common, split, unseen, distractors |
| Query | 0 through 3 |
| Queried bits | 00, 01, 10, 11 |

## Checks before scoring

Execute each quartet in the registered permutation with the original noise.
Read both pages in native order. Keep the two sets of 16 unpooled writer
vectors and the two normalized, separately pooled summaries for slot zero.
Disable copy and teacher inputs. No label, address, bit offset, archive
identity, layout information or grouping may enter the heads.

For all 480 quartets require the ordinary reader on the original instance
to reproduce the restored observation's entire selection trace, gathered
values and 96 logits exactly. Check the full input archive and both valid
addresses. Verify final order separately by scanning only the visible
prefix. Stop on any miss, with no substitution or case filtering. Test
the no-memory mask, reversed batch and mutated final block separately on
every quartet. Preserve the original absolute tolerance of 0.00002 and
require exact ordered addresses and no feature change under mutation.
Use the same five reader passes for both representations and every head.

Only after all observations are fixed, independently decode the changing
bit on each selected page using quartet differences and verify the query
keys, canonical bits and equality labels. Fixed distractors must never
supply these labels. Store labels separately from features. Require an
independently retained SHA-256 commitment to the new private manifest
covering source, inventories, controls and all four exact arrays. The
caller verifies the old fitted heads and handles all scoring separately.
