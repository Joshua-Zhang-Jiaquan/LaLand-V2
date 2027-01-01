# Can the selected raw pages support an answer?

A CPU calibration for the generated [two-record](../equality_probe/DESIGN.md)
and [competing-record](../equality_probe/BINDING.md) probes. The original
students failed to answer all versions of a layout despite high retrieval.
Before fitting the following readouts, fix the entire design here. No
student update, held-out corpus, teacher, accelerator or deployment is involved.

## Available information

Use the same 192 training quartets, 24 new quartets at each length and 12
layouts of 16 competing-record cases. The new quartets and layouts have
already been used for diagnosis. Use the existing lexical lookup and selector
on the complete prefix, including the last query page. Obtain the two
historical pages **only** from the selected addresses. The latest page, the
unseen block, negative addresses and missing or disabled pages cannot become
features. Ignore the order of the two retrieved pages in the main treatments.
Only the scorer checks expected addresses. A retrieval miss stays in the
denominator. Abort on an invalid address, unequal implementations or future
dependence. Include no labels, answer candidates, noise, sample numbers or
other histories in an individual prediction.

Check every address against an independent prefix scan. At representative
cuts check the full lookup including the dummy block and with all its IDs
changed, batch permutations, singleton operation and disabled retrieval.
Use the actual selected pages even though both training values occupy a
known position. The transform never receives that position.

## One matched step

For selected token IDs a and b at offset j, form one unit feature for
(j, min(a,b), max(a,b)). Use all 16 offsets. Compare with shared additive
weights on (j,a) and (j,b), half a unit each. Repeat both treatments pooling
features across offsets by omitting j. In an additional fit retain all 16
pair features but rotate the second page one slot cyclically before pairing
in native retrieval order. The rotation deliberately breaks alignment.
For the aligned fit, remove the first, second or both pages at prediction.
A pair requires both, so the masked head emits uniform logits by construction.
Also remove either page in the additive fit, preserving half weight on the
surviving page. Report these checks separately from the fitted controls.

Start each sparse 96-way head at zero with no intercept. Take one gradient
step of size four on the mean full-vocabulary cross entropy of the same
768 generated training rows. Equivalently, accumulate each observed feature
times the target one-hot vector minus the uniform vector, divided by 192.
Use exact counts until the final scale. Score each row independently through
all 96 logits, with the lowest ID breaking a tie. Absolute NLL depends on
the fixed step scale and feature norm. Do not select a scale or compare
sample efficiency with a neural optimizer.

## Checks and scope

Report full-vocabulary mean NLL, greedy accuracy, complete groups and
strict signs of the two answer logits on all panels. At four records the
primary unit is one layout of 16 questions. Also count all-correct groups
at fixed archive and fixed question. For each fixed archive, compare all
four single-name changes and both double-name changes. One change flips
the answer. Changing both preserves it. Report how often the greedy ID
changes and how often both endpoints are correct.

With consistent retrieval, nuisance features occur equally often with
each training label within a quartet. Only the aligned pair at the edited
offset separates the labels. The two binary values never occur as filler,
so the four combinations seen in training suffice even with shared offsets.
We expect perfect aligned decisions and zero complete layouts with additive
or shifted features. Report all results even on failure. Success is an
access and implementation check. Memorizing the small pair table on this
format cannot demonstrate unseen-value reasoning, natural-language gains,
a neural mechanism or a speed advantage.
