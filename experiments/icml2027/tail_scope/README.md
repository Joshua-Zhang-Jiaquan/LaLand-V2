# Eligibility for a fixed training-source diagnostic

[Scope](DESIGN.md) · [Physical verification](status.json) · [Original selection](../paired_tails/README.md) · [Frozen comparison](../distant_opening/DESIGN.md)

## File metadata

The two metadata replays located all 40 scheduled parents across 20 physical
units. Both reproduced the earlier schedule, full-parent membership commitment,
extent checks and counts. Each proposed prefix has 270,336 to 393,216 IDs.
The last ID that can change is at least 266,241 positions before each target.
The candidate sample has 19 math pairs and one Chinese pair. Each direction
contributes 256 targets. No token payload was read to derive these counts.

The [guard](guard.py) also traverses the training member table and checks
positive source weights, homogeneous non-null group metadata, excluded paths,
content and prefix collisions, and overlaps with other assigned positions.
This includes the post-screen linked assignments for exclusion only. It
never loads a linked row. The initial screen stays represented by its digest.
No private evaluation inventory is used.

## Source validation

The original training builder hashed the complete record. It assigned only
the first `take` IDs to the training row. The validator reads an exact
physical extent, verifies its full digest and checks that the assigned prefix
equals the end of its independently authenticated ordinary row. The view
begins beyond that prefix. Both hashes and the assigned bytes must agree.
The original training exclusion rule is applied inside the
[separate filter](../tail_filter/README.md), with no caller-provided queries,
case-level results or text exports. Check the training snapshots and
dependency identities before running the full validation. Keep both
qualification files private until verified and release one aggregate
only. Do not proceed on an incomplete, changed or rejected panel.

From the ICML directory with the one-thread environment specified in
[the comparison](../distant_opening/README.md), the first command uses only
metadata. Run the next two independently in a controlled CPU environment
with the original tokenizer, curation filter, NumPy and PyArrow dependencies.
The model environment and evaluation files are unnecessary for qualification.

~~~bash
umask 077
python -B -m tail_scope --pilot "$PILOT" | cmp - tail_scope/status.json
python -BP -m tail_scope.qualify --pilot "$PILOT" > "$FIRST"
python -BP -m tail_scope.qualify --pilot "$PILOT" > "$SECOND"
cmp "$FIRST" "$SECOND"
sha256sum "$FIRST" "$SECOND"
~~~

Replay requires private access to the original canonical source files.
Neither a positive inventory result nor equality of two runs certifies
that the texts are independent, uncontaminated at a semantic level or
useful for distant prediction. This check does not change the training
schedule, authorize additional training examples or admit a model.
