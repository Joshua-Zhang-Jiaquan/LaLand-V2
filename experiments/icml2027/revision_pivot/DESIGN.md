# Does the reader follow a revision within the same source band?

The [order comparison](../revision_intervention/DESIGN.md) found that H1
often followed the newer value with either presentation order. In the
[linked generator](../../hl-block200/links.py) every original earlier
record starts in 128-token slots 2–31 and every original later record in
slots 40–77. A reader can therefore prefer a coarse absolute band without
comparing two writes. This frozen development intervention moves both
records of each key into the same band and changes the age of a fixed
page.

## Fixed inputs and interventions

Use only the existing eight 16,384-token update documents returned by
`evaluation.linked.documents`, four in each language. The caller verifies
the full registered linked inventory before selecting the update subset.
Use H1 and F2 at step 4,096, identical CPU BF16 settings and the original
question seeds. No model, training, corpus, lexical rule or token budget
changes. Bind the source revision, code, tokenizer, checkpoint identities,
precision, the 24 world fingerprints and scoring order before evaluation.

[panel.py](panel.py) exposes `original(meta, tokens, annotations)` for the
unrelocated baseline and `build(meta, tokens, annotations)` for the two
pivot worlds. The generator checks the source fingerprint, original
announcements, distinct bindings, geometry and descriptor. A world
fingerprint binds the source identity, page assignment, scoring labels,
entire clean token stream and all 16 alternate query blocks. Only
`prefix(world, j, control)` is visible to a reader. The complete world
contains answers and must stay private.

Group each half of the 16 questions into two quartets via PCG64 with
SeedSequence [42, language ordinal, document index]. The assignment
depends only on the registered coordinates. Each quartet owns four
previously occupied slots per band and supplies two keys to each band.
For each band sort its slots by physical position. P denotes an immobile
pivot page and O its companion. A and B are two distinct keys.

| World | First | Second | Third | Fourth | Newer A | Newer B |
|---|---|---|---|---|---|---|
| 0 | A-O | A-P | B-P | B-O | A-P | B-O |
| 1 | B-O | A-P | B-P | A-O | A-O | B-P |

Move the **entire 16-token page** including the original trailing four
tokens. Swap only the two outer pages between worlds. Each pivot keeps
its contents and absolute position while changing relative age. Both
pages remain more than 4,096 tokens before their query. The token
multiset, occupied slots and all nonrecord pages are unchanged.

Each half-document has one member of every combination of band, pivot
side, and whether the pivot carries the original latest value. The eight
first questions cover these cells once as well. For a document index at
ordinal r in (23, 27, 31, 35), the first question uses band r mod 2,
side floor(r/2) and pivot provenance (r mod 2) XOR the language ordinal.
The two sides of a quartet in the same band share the provenance bit,
which reverses in the other quartet of that half. This balances original
value preferences even within each world.

## Announcements and prompt pairing

The final 2,048 tokens stay byte-identical across worlds. At each cut,
the scorer defines the updated answer solely from the physically later
page. Never use the current original announcement as the relocated
target. Every earlier announcement remains the original text, including
when a prior key now has the opposite chronology. This controls the
visible query history at the cost of occasional contradictory examples
for other keys. Report all eight first questions separately. Their
prefixes contain no earlier answers. Later questions cannot isolate
effects of contradictory history.

For every layout, compare the original prompt with a control at the
same cut. In just the final visible 32-token block, exchange the d-token
descriptor directly preceding the key with the first d tokens of the
block. Require nonempty, disjoint, unequal slices. Preserve the final
eight key IDs. This moves the template without adding material. It can
change retrieval and leaves the displaced descriptor visible. It tests
reliance on the adjacent wording, without establishing understanding of
the opposite instruction. Fork from an identical writer state immediately
before that block. Discard the alternate branch and all generated outputs.
Advance only on the original announced text for the next question.

## Address audit and cost

Recompute the unmodified lexical pair on every visible prefix. Verify the
ordered result against the independent exact-ID implementation in
[bridge_probe/control.py](../bridge_probe/control.py). No previous hit
list, support annotation or missing page may substitute for retrieval.
The [canonical order](panel.py) compares the SHA-256 digests of the two
selected 16-token pages serialized as little-endian uint32, using page
bytes to break a digest tie. Byte-identical pages keep their input order.
The two true records have distinct values. When both are present in
both worlds, check that their ordered token contents are identical
across worlds even though one location changed.

Prepare the complete neural read in canonical order, moving the selected
page IDs together with all dependent K/V, copy, and position features.
Recompute the plan and bank if the order changes. Record any extra
selection and preparation cost. Never replace the pair by known evidence.
Keep the automatic recent page and both historical slots unchanged in
number. Finish the same greedy four-token decode before scoring.

Three layouts × eight documents × 16 questions × two prompts give
768 four-token decodes per model. With immutable prefix reuse, each
layout-document requires 16,352 clean positions and 16 extra 32-token
control commits. That is 404,736 committed positions and 3,072 generated
positions per model, excluding independent checks and read preparation.
Verify streamed and full-prefix parity before relying on reuse. These are
logical budgets, without a measured latency claim.

## Outcomes fixed before scoring

The primary endpoint for each key is one if **both** intact-prompt
worlds emit their own later four-token value exactly. The primary effect
is H1 minus F2 in this rate across all 128 keys. A fixed source identity,
constant canonical slot or original announcement cannot be correct in
both worlds. Keep retrieval misses in the denominator and count exact
answers even without complete evidence. Report paired wins and losses
and each method's rate.

Also report the following paired diagnostics.

- Count exact later, exact earlier, neither, unchanged predictions across
  worlds, both pages retrieved, and both-world success conditional on
  complete retrieval in both worlds. Use fresh support counts for this
  layout. Give denominators and leave empty conditional rates undefined.
- Split by early versus late band, original pivot provenance, language
  and first question. Count the rate of choosing the fixed pivot when
  it becomes newer versus older. Two-sided success requires an actual
  change of the predicted value.
- Repeat the same crossover comparison under the moved descriptor.
  Compare intact and displaced cues within model and report routing
  changes. The route-stable sensitivity uses keys with complete support
  in both worlds under both prompts. It cannot replace the full comparison.
- Compare the unrelocated original with the mean of the two per-world
  correctness indicators on the same key, separately by prompt. Also
  report the intersection with complete original and both-world retrieval.
  The original has only one chronology, so it has no both-world endpoint.
  The old native-order or GPU result cannot serve as this canonical-order
  baseline.

Use one shared matrix of 10,000 paired bootstrap draws seeded at 42.
Sample four whole documents with replacement within each language,
retaining all keys, groups, layouts, prompts and models together. Report
pointwise percentile intervals. Eight reused documents provide limited
resolution and no training-seed uncertainty. A win within both bands
still permits a monotone absolute-position preference, since choosing
the larger physical index always chooses the more recent write here.
The intervention cannot establish general temporal reasoning or factual
authority.

## Synthetic verification

From the repository root run the following with NumPy installed.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s experiments/icml2027/revision_pivot/tests -p test_panel.py
```
