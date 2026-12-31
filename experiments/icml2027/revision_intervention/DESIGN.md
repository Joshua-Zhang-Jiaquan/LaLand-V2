# Does H1 follow the newer record or the order of the input pair?

All four models had both versions in the two selected pages on 111/128 linked revisions at update 4,096. H1 answered all 111 of these correctly. F2 answered 87 correctly. This discovery motivates a frozen order intervention. The primary development comparison is **H1 and F2 at 4,096**, with F1 and H2 as secondary controls. Earlier reports measure the native path on GPU. These comparisons run on CPU in bfloat16. Differences in arithmetic and any disagreement in native answers must be reported.

Preserve the original clean prefix including all earlier gold answers at the same boundaries. First select the trained lexical pair of historical pages. Evaluate three greedy decodes with exactly the same checkpoint, prefix, query, selected page set and writer state.

1. Take the original order.
2. For queries where the final four visible tokens have a unique continuation position on both pages, place the later page first. Leave all other orders unchanged.
3. Use the same eligibility rule but place the earlier page first.

Use the criterion already implemented in [the original order study](../revision_order/DESIGN.md). The new experiment uses only update documents in the linked panel. No support annotations enter eligibility, selection, pair ordering or generation. Compute the order-dependent plan and attention bank again with forced addresses, retaining the original K/V rows in their new order. Share an answer only for an identical address tuple. Decode all four IDs before comparing to the two target versions. The other questions constitute existing independent controls in the earlier order study. Do not assign a missing second hit or substitute privileged pages.

Report exact latest and stale counts for all 128 questions at each order. Report the same counts on the preregistered 111 dual-support rows. The primary comparison is the change in H1's latest-answer rate under Earlier versus Later, with F2 using the same treatment. If both models choose based on rank, query newness may be confounded with the order of the address. If H1 remains robust, the next test must move source locations or cues before claiming generality. A count of the first target word already favoring the older page can identify where a failure begins. Separate margins on the first token when both records begin with the same ID. Use one paired bootstrap resample per whole document within language, seed 42, 10,000 draws. Independent training-seed uncertainty is out of scope.

This check only addresses internal use of the selected pair. No training, inference default, routing index, ordinary benchmark, or sealed scoring change follows from the result.
