# Which placement changes are observable?

[Prior design](../position_control/DESIGN.md) · [Reader](../chain_pointer/reader.py)

Before fitting any additional reader, quantify whether within-page repetitions could let it distinguish the movable targets. Reuse only the eligible training questions from the fixed two- and four-view placement experiment. Do not change that experiment or any nomination condition. No additional model predictions, observations outside the training packet or use of a benchmark. This follow-up was motivated by the proof for fixed weights. The packet was already used for earlier exploration. The first placement replay finished and passed its arithmetic checks before this follow-up was registered. Its aggregate SHA-256 is `8bf7bc1f57c2862c09eb8f7116482448aa9bbdec65cca4a1dccb8406f7a9c973`. Do not proceed if an independent replay disagrees.

## A limit that does not require fixed addresses

Represent a tuple of valid input IDs by their index of first occurrence in the flattened input, preserving positions and missing markers. Two tuples have the same representation if and only if a bijection of vocabulary IDs maps every position of one to the corresponding position of the other. The forward implication follows by matching equivalence classes then extending the bijection over unused IDs. The reverse implication follows because equality is preserved.

Consider any deterministic reader that sees only the retrieved pair, query and unchanged ID-independent side information. Suppose simultaneously renaming all valid IDs renames its output, with abstentions preserved. For each question partition the views by the complete equality pattern of its input. In a class of identical patterns, at most one view can output the correct first ID. Its original location is unique, and the displacement changes that location. Under the corresponding renaming, the ID at the first location must change. Thus at most D views can have an exact answer, where D is the number of distinct patterns. The reader can even change its attention weights between classes.

Report this limit separately for the raw pair and for the frozen post-selection support. Supplying fewer IDs cannot produce more distinct classes. Check the result by constructing the forward and reverse maps and an independent pairwise equality test, including on the gold position. Test synthetic renamings and counterexamples. The bound can be loose. It is not a score attained by a model and does not apply to vocabulary-aware neural representations.

## Smaller repetition feature

A proposed page-local cue is a Boolean at each position indicating that the same ID occurs earlier on that page. Consider reweighting the frozen nonnegative address weights solely from this cue and original fixed weights, separately within each retained page. The unique first ID must be the strict largest individual weight within its page to win against every other pooled ID. Within any group with the same cue on that page, at most one view can win. Count the distinct cue patterns D on the target-bearing page. This bound concerns only that local reweighting rule. The same logic with all within-page equality relations gives a second local bound.

## Reporting

For k equal to 2 and 4, tabulate questions at each D, total ceilings across all views, and the number of questions with more than one distinguishable placement. Report all tasks and first queries. Reproduce in a second process. The view transform and the primary placement result are unchanged. Keep each ceiling separate. A large number of distinguishable views does not show a feature knows where the target moved. Report no gain without a separate training-only experiment, and do not fit a repetition cue if it cannot raise the fixed bound at all.
