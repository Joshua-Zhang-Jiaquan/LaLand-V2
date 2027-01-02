# Can a page predict a word without continuing a seen bigram?

[Constructed interruption](../interrupted/README.md) · [Calibrated recent memory](../calibrated_cache/README.md)

## Motivation and scope

A 23-page posterior gained on average against the calibrated crop but
missed the distance criterion in one split. Its global comparator could
discard rare long matches in favor of the latest four. Give a stronger
baseline **every** successor of a long matching suffix, then ask what a
separate page state adds. A positive answer could still reflect topic,
frequency, or the first token of a longer repeat. It would not imply
semantic binding, natural long-document understanding or a use for a
second neural query.

Use exactly the [earlier assignment](../interrupted/DESIGN.md) of the 240
ordinary development histories, their paired controls, domain blocks,
distractors and splits. Reproduce the calibrated parent byte for byte
before evaluating. Every page contains 12,288 IDs. With 22 same-domain
distractors this yields 286,720 constructed memory positions. The
nearest aligned source token is at lag 274,177 or greater. The F2
neural distribution at step 11,778 always sees the same last 4,096
positions. It includes the original trained pointer. Score the last
256 true tokens in order. The windows inform this design and the
evidence remains exploratory. No training, new held-out access or
activation of the earlier conditional routing study.

## Strong copy baseline B

Let R be the calibrated recent forecast. It sees no opening. Before
predicting, find the longest available key among the final 16, 8 or 4
visible IDs that has at least one successor within an earlier page.
Pool **all** such successors across the 23 pages at that one length.
Count duplicates. Never cross a page boundary. The empirical law is C.
With no match, emit R. Otherwise use

    B = (1 - a) R + a C

where a is the posterior mean of 0, 1/32, 1/2 and 15/16 with uniform
initial weights. Each length has its own state. Multiply only the active
weights by their forecast probabilities after accepting each target.
The order-free pooling avoids an address prior and the four-posting cap.

## Candidate and falsifiable property

Let U_j be all distinct IDs observed in just one opening, page j.
A word can occur many times there. Let M_j count these types and let
E_j(u) contain those that appeared immediately after the last observed
ID u on that page. Put r = 1/32. For a nonempty page vocabulary define

    Q_j(v) = (1 - r (1 - |E_j(u)| / M_j)) B(v)
             + (r / M_j) 1{v in U_j and v outside E_j(u)}.

For M_j = 0 set Q_j = B. The coefficient returns blocked mass to B.
Each law sums to one. Put half the prior on B and divide the remainder
equally among the Q_j. Predict with the normalized mixture A. Update
the weights by multiplying by the component probabilities of each
accepted token only after its forecast is fixed. Reset all states at
each suffix. No index is told which opening is aligned.

If (u,v) occurred on **any** earlier page, v is either shared, absent
from a given U_j, or excluded there. Thus A(v) is at most B(v).
Every strictly positive gain of A over B requires a bigram unseen
within all 23 earlier pages. This property concerns the additional
state. R and B can both copy. The property does not exclude a match
with recent text, a nonadjacent match or a first word of a repeat.

## Controls and checks

Compare A with each of the following seven alternatives.

* B alone measures the extra vocabulary prediction.
* Pooled updates only a choice between B and the uniform average of
  the Q_j, initially half each. This has the same candidates and
  initial forecast but no persistent relative page weights.
* Disabled keeps the full index and B, replacing the aligned Q_j by B.
* Removed rebuilds both indexes without the aligned opening. Its
  22-page state still starts with half on B.
* Exchange rebuilds both indexes after substituting the reciprocal
  partner's opening. Filler order stays fixed.
* R alone measures gains over a crop.
* Native uses the frozen neural forecast.

In addition test B directly against R, removed B and exchanged B. Run
these as a separate three-comparison family. Report both families even
when the primary result fails. Never infer the incremental benefit of A
from the total gain over R. Verify normalization, causal prefix
invariance, page permutations, empty support and the bigram constraint
with generated data. Independently verify actual matched counts and
eligible observed IDs, telescoping likelihoods of the adaptive mixtures,
and the log(2) upper bound on cumulative excess loss over B.

Use the same 120 reciprocal pairs and two donor-conditional splits as
the parent. Positive gain is comparator loss minus candidate loss.
Average both directions per pair. Each split uses 15 pairs per domain,
10,000 stratified pair draws with seed 42 and the parent's 97.5th
percentile of the maximum standardized absolute centered deviation
across its family. This allocates 2.5% nominal error per split within
each family. Report pointwise 95% bands descriptively.
Require positive scale, strictly positive joint lower limits and
positive means after removing up to three largest positive pair gains
in each split. B must clear all three of its
comparisons to support an exact-copy distance result. The incremental
state must clear B, pooled and disabled for an added page effect. Also
require removed, exchange and R for any distance interpretation of A.
Native is descriptive. The two families are separate exploratory
questions. Neither split is independent of the other's materials.

Report raw word payload, sorted positions, unique-owner array, page
sizes and every retained exclusive bigram. Count four-token postings
visited before testing longer keys. Include the maximum over queries.
Account for mixture state separately. Build scratch, temporary
histograms and Python allocations are outside array payload. Scoring
an observed target does not benchmark full-vocabulary decoding.
Do not infer timing or GPU cost from these counts.
