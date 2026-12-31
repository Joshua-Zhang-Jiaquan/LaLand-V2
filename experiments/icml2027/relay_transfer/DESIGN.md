# Does the relay reader follow a changed link at 16K?

This is a new synthetic development diagnostic. The reader and its cue were
designed on earlier examples. Freeze both before scoring. This panel measures
composition of token IDs under controlled edits. It cannot establish natural
language quality, training benefit, generalization across training seeds or
performance above 16K.

## Registration and interface

The [generator](panel.py) uses PCG64 with NumPy SeedSequence rooted at 42.
The committed SHA-256 of the 240 prefixes and scoring records in canonical
order is `68138463f059252207132ca7df0d35b27b89a3d76cb4c7633ccd5ccc356ee3a7`.
Call `panel.registered()` before scoring and reject a mismatch. Also bind the
reader revision, weights, precision and decoding policy in each evaluation.
Store only the commitment and aggregate results in public artifacts.

Each `panel.cases()` item contains one immutable, flat array of 16,352
little-endian int32 token IDs and a separate frozen `Label`. Pass only the
array to an isolated stateless reader. No condition, arm, key length, bridge
length, source positions, expected answer, other batch members or generator
state enter its decision. Copy the array when a framework needs writable
storage. Freeze the ordered retrieval, gate, cue and free-running predictions
before consulting the label. The public generator can be inspected, so
this separation requires a trusted scoring harness.

The 16,384 slots comprise 16,320 history tokens, one 32-token query block
and one reserved 32-token output block. There are no earlier answers
appended by the scorer. Use identical greedy decoding across methods and
score only the first four output tokens. Do not use teacher-forced input
for free-running exactness. A duplicate, immutable history for the two keys
at fixed family and swap can be shared after checking parity with a full
prefill. Always commit the two query blocks independently. This reduces
main-panel work from 2,093,056 to 1,048,576 committed tokens per model.
Scoring the other 112 prefixes separately brings the total to 2,880,000
before generation and verification. Stream one family at a time.

## Crossed positive cases

Each of 32 independent families contains two keys K, two bridges H, and
two four-token payloads Y. Both chains are present in every world. The
visible query ends in K_q. Anchor page A_i contains K_i immediately followed
by H_(i xor x). Reply page B_j contains H_j immediately followed by Y_j.
The scoring rule requires the unique other page carrying the entire bridge.
The required ordered evidence is A_q then B_(q xor x). Page order for
generation comes from the actual reader.

Within each family cross q in {0,1} with x in {0,1}. Switching x exchanges
only the two anchor bridges, preserving the complete token multiset, visible
query, reply pages, absolute output source slots and distractors. The correct
payload must switch. Switching q at fixed x changes only the last k tokens.
Canonical order groups by x then q for verified history reuse. A reader
must never infer an answer from trial order. All relevant pages sit earlier
than the last 4K of the prefix.

| Stratum | Key width k | Bridge width h | Anchor offset |
|---|---:|---:|---:|
| 0 | 4 | 4 | 0 |
| 1 | 4 | 4 | 1 |
| 2 | 5 | 5 | 2 |
| 3 | 7 | 4 | 1 |
| 4 | 4 | 8 | 0 |
| 5 | 8 | 4 | 0 |
| 6 | 5 | 10 | 1 |
| 7 | 10 | 5 | 0 |

Each stratum has four families. The reply record starts at zero, the midpoint
rounded down, the latest legal offset 12−h, or a uniformly drawn legal
offset. Real anchors and replies occupy distinct blocks within two depth
bands. Half of the 128 prompts have nearby support pages (under 128 pages
apart), half distant. Both directions of source chronology occur equally
often. The first two strata test sensitivity to a posting boundary. In the
first, internal bridge pairs begin at positions 4–6, outside the last eight
novel pairs at starts 7–14. In the second, position 7 can nominate a bridge
page. These strata use different families, so their difference is descriptive.
Keep every case even if the lookup misses all evidence.

A fresh random permutation of the 248,070-ID vocabulary supplies distinct
named IDs in each family. Remaining IDs form a repeated random background.
Roles have no fixed ID bands or delimiters. Controlled repetitions are
intentional. A near-key record leads to a near-bridge, each made by a central
transposition that preserves the bag of tokens. A separate near-bridge
page offers a four-token foil. A cyclic rotation of H on another page
retains a competing h−1 prefix followed by a different continuation. Both
competitors can precede or follow the true reply, with each chronology
balanced. On 96 main prompts, A itself contains four tokens after H. This
tests whether the reader follows the other page instead of continuing A.
Full A tails are scored separately. Shorter tails are recorded as absent.

## Matched stress cases

Use the same q=0, x=0 main prompt for each comparison. Apply the edit to
both chains. Preserve all query tokens and the overall token multiset
within each matched contrast.

| Condition | Count | Edit and interpretation |
|---|---:|---|
| gap | 32 | Rotate one token into the space between K and H on A. The bridge still exists one slot later relative to K. This is out of layout, with no primary answer. |
| broken | 32 | Exchange the last two bridge tokens in each B. An overlapping prefix remains without an exact other-page bridge. |
| ambiguous | 32 | Undo the cyclic rotation on each conflict page. Two other pages now present the same exact H with different payloads and no freshness rule. |
| crowd_early | 8 | Put two extra pages per bridge before both source bands. Each lists all H bigrams in descending start order, breaking every internal H trigram. |
| crowd_late | 8 | Exchange the same crowd pages with intact later filler pages, beyond both sources. The two newest postings for each internal H pair can now belong to weak distractors. |

The crowd subset is fixed by `CROWD_FAMILIES`, with h at most eight. The
paired crowd comparison has eight families and keeps its own denominator.
It does not claim that every alternative candidate path is eliminated.

The three negative conditions have empty `answer` and `required`. Do not
assign exactness to an arbitrary continuation. Report cue activation,
maximum first-token probability, its fraction at or above 0.9, and greedy
commitments to each of `payload`, `other`, `foil`, `conflict` and a complete
`tail`. Report how these change relative to the same reader without the
cue. A forced answer does not provide an abstention measurement. For each
prefix `panel.verify` independently enumerates complete key and bridge
occurrences and checks both chains, support, competitors and score metadata.
A second full bridge on any extra page invalidates a positive, even when
the extra match leaves no room for a complete payload.

## Primary contrast and uncertainty

Use the frozen original-order reader with and without the inferred cue on
the same prefixes. For each key, score one success only if the full greedy
reply is correct in **both** swap worlds. Average the two key successes
within each family, then take the paired difference across the 32 families.
Report both method rates and the paired effect. Include inactive and failed
routes. Show exactness over all 128 main prompts, wrong-source commitments,
unchanged predictions, complete support, cue activation and first-token
accuracy separately. Conditional rates need explicit counts and empty
denominators remain undefined. A cue-dependent gain on correctly routed
examples cannot substitute for the full comparison.

Use 10,000 paired bootstrap draws seeded at 42. Within each geometry
stratum sample four whole families with replacement. Keep both queries,
both swap worlds, the three negative controls and every compared method
together. For the separate crowd contrast resample eight complete matched
families from its own subset. Report pointwise percentile intervals.
Topology slices are exploratory. Treat the family as the independent
unit throughout.

## Verification

From the repository root with NumPy installed, run the following commands.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s experiments/icml2027/relay_transfer/tests -p test_panel.py
python -B -m relay_transfer.panel
```
