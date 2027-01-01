# Can both operands affect an answer when they are over 131K positions away?

Follow the [original distant-sum development protocol](../distant_sums/README.md) at 262,144 positions for the flat F1 and F2 checkpoints at update 11,650. Run only after their development gates, including the extra 131K check, pass independently. Training continues under its existing decisions. No training selection, sealed split, extra GPU or standalone 524K task is part of this diagnostic. This comparison does not cover H1 or H2.

## Why this comparison

The [retrieval gate](../gate_margins/DECISIONS.md) tests whether the reader can recover existing text. Here, two records are deliberately easy to locate. A family contains four versions of the same context. They differ at just two remote digit positions. All four correct leading digits differ, and none occurs in the two evidence pages or the final query page. A correct response cannot come directly from copying a leading answer digit from those pages. Other occurrences in the background are possible. This is a controlled arithmetic test, with no claim of general reasoning.

Use all 20 English and 20 Chinese families and the three generated digits per prompt. Pair all interventions on the same 160 prompts and retain failures. The reader receives the prompt without the target or page hints. Inspect exact three-digit accuracy, families with all four correct, both pages retrieved, leading-digit four-way credit with fractional ties, first digit NLL, both operand margins, and the existing controls with feedback, copying, linear memory, sparse lookup or all memory disabled. Count exposure to answer IDs among the selected pages. Report the ten-thousand-draw stratified family intervals, the original fixed analysis seed and seed 42 for training.

Keep **joint exact generation** distinct from the four-way probability score. Getting one variant per family can be achieved by ignoring the edits. A model that uses only one operand can solve at most two variants per family. Even a positive average margin for each operand is compatible with zero joint successes. Report the F2 versus F1 paired effect and both checkpoint levels. The intervals are conditional on this panel and training seed. The many modes receive no multiplicity correction.

## Frozen development inputs

The release verifier used both long-development languages. It checked the tokenizer, labels against the constructed operands, matched changes, order, carries and evidence distances before reading either checkpoint's result. The shortest gap from an evidence page to the query page is 137,920 positions, the longest 255,552. These are gaps in a 262,144-position stream and remain below the target for a direct test of dependencies longer than 262,144.

The panel commitment is `c3524ad79914e1c355aeadae5d1fdc4608aaf789bca5cfd71e58e195dedf1768`. The [source procedure](../distant_sums/__main__.py) retains each family privately and checks its cumulative receipt on resume. Repeat its `replay` operation for each reader and once more for F2 with F1 as the base. Keep only verified summaries and aggregate replays in version control.
