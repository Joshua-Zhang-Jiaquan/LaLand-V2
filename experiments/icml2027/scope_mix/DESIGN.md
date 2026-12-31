# Can two address ranges share one linear state, decoder and vocabulary projection?

Locked on December 31 before scoring this policy. The [native 131K diagnostic](../source_131/README.md) already showed sensitivity to older text and no clear advantage over 65K. The first-block history decision missed its baseline. An exploratory equal mixture of both **complete** history predictions lowered loss relative to that decision but requires two sets of neural predictions. The question here is whether we can exploit both address ranges with a single neural prediction.

## Intervention

Use only the two registered F2 snapshots and 36 reciprocal pairs in the [131K design](../source_131/DESIGN.md). Step 10,882 is an exploratory baseline. Step 11,394 after 131K training is the primary endpoint. Use all 72 original and 72 exchanged histories. Keep these later training inputs out of recipe selection. There are three English pairs, 33 math pairs and no Chinese or QA. No held-out or benchmark cases.

Keep the ordinary global 131K predictor, corrected linear state, two evidence queries and sparse reads. Compute its normal vocabulary distribution and pointer. Retain the ordered evidence pair the same lexical algorithm would choose with its index restricted to the final 65,536 positions of the 131,072 crop, including the scored suffix. The start page is 4,096 (zero-based). Derive that pair from the complete existing candidate list before cropping it to the top two. Keep the native ordering and fallback rules. The aligned input starts and query offsets are fixed by design before observing any labels.

Reconstruct the alternate pointer using the actual queries, gates, copy keys and alignment weights from this same reader, now with the restricted page pair. Keep the same decoder hidden vector everywhere. Use a fixed equal mixture of the two normalized token probability distributions. Do not average logits. Neither pointer can change the neural state. If ordered pages agree, both predictions must match. No routing fit, learned parameters, second writer, second page search, second state transition or second vocabulary projection.

## Checks before analysis

Use the authenticated CPU BF16 checkpoint, one thread, the same prefix partitions as the baseline and original 64-target vocabulary tiles. Require exact agreement of the native FP32 loss and its pointer-disabled control with all archived terms. Verify every original, exchanged and restricted ordered page tuple against the earlier independently computed address commitment. On the first pair in each domain check direct probability assembly using a dense vocabulary, normalized sparse terms and a mutation of future targets. Rebuild native pointer terms, instrument decoder and projection counts, and keep exact likelihood matching wherever addresses agree. Small generated cases exercise fallbacks and collisions.

## Decision rule

The primary contrast is native 131K loss minus mixed loss on the original inputs. Also require a strictly positive paired 95% lower bound against the restricted pointer alone to attribute a benefit to mixing. For a useful extension require positive lower limits on **both** the archived 65K loss minus mixed loss and the mixed loss on exchanged minus original inputs. Compare with the costlier equal mixture of complete 65K and 131K neural predictions. Measure first slots vs later slots, signed benefits on changed-address blocks, decision counts and contributions on the complete population. Keep both endpoints, the paired change across training and all failures. Use 10,000 shared whole-pair bootstrap draws at seed 42, within domain, weighting pairs equally.

Use FP64 probabilities from the observed scores for the matched native and alternate distributions. Disclose rounding against deployed FP32. A projection count measures algorithmic work only. Extra archive gathers, pointer terms and memory traffic still cost time and space. No inference speed, retrieval benchmark, independent seed or generalization claim follows.
