# When can a frozen address proposal survive a single erasure?

The strict check retained all 119 successful indirect answers in the S17 development packet. It rejected the mixture on every span, revision, arithmetic and single-key example. Its acceptance pattern could identify this particular query format. Applying it to a general language model would discard useful answers. The natural-text bounds below cannot establish a benefit over the native checkpoint.

This is a post hoc CPU diagnostic outside the registered screens. The [protocol](DESIGN.md) was fixed after the aggregate natural-language result was known and before replaying the new decisions. No threshold was fitted. All decision features come from committed history. This replay required no training, language-model forward pass, test case or confirmation score.

## What is held fixed

The [existing selector](../chain_transfer/README.md) chooses either the first page or both protected pages using training-only coefficients. The neural checkpoint remains at update 512 with its original lexical route. The separate protected raw-ID index and synthetic relay belong to the [half-strength intervention](../chain_dev/README.md). A candidate can change only the first four slots of a 32-token block. Each accepted block retains that exact intervention. Rejection returns the whole block to native scoring.

The [new decision](gate.py) freezes the selected support and erases one of the 16 visible IDs at a time by replacing it with an unseen ID. It accepts a complete proposal only when every trained destination still picks the same winner under every erasure. It never repeats the archive query or selector. The checks condition on the same retrieved pair. They cannot tell whether a different retrieval would have been appropriate under a perturbed prefix.

Each rule receives the same prefix. Complete requires four committed winners even for three-token references. Majority applies the [visible reuse veto](../evidence_guard/README.md) to those winners. Joint and expanded joint use the [pretrained synthetic classifiers](../selective_copy/README.md) with their own companion reader on the original protected pair. These controls require classifier acceptance and agreement of all four winners with the selected proposal. They combine two changes, so a difference cannot be attributed solely to calibration.

## Exact replays

For each query the original CPU BF16 receipt stores both predictions as scores. A switch reads the complete native or mixed score after deciding on the prefix. Each later prefix contains earlier clean answers. This makes a binary switch exact for these cases and the original reveal randomness. Neither branch sees generated answers from preceding queries. Free-running trajectories would require new inference. Initial accuracy is the first fully masked slot-zero argmax. The reveal can change that slot before generation ends.

| Rule | Accepted / 512 | Exact / 512 | Wins / losses vs native | First query / 32 | Answer NLL | Net single-key / 40 |
|---|---:|---:|---:|---:|---:|---:|
| Native | 0 | 235 | 0 / 0 | 15 | 3.0220 | 4 |
| Half-strength | 512 | 363 | 129 / 1 | 23 | 1.1925 | 40 |
| Complete | 507 | 364 | 129 / 0 | 23 | 1.1914 | 40 |
| Majority | 492 | 363 | 128 / 0 | 23 | 1.1956 | 40 |
| Joint agreement | 151 | 323 | 88 / 0 | 21 | 1.5658 | 26 |
| Expanded agreement | 170 | 329 | 94 / 0 | 21 | 1.5141 | 9 |
| Stable | 119 | 354 | 119 / 0 | 23 | 1.0884 | 4 |

The 512 linked questions cover 32 documents, 16 questions per document. Causal NLL weights all 1,999 answer tokens, with the denominator recomputed inside each paired draw. Complete-only avoided the one revision loss of the unconditional intervention. The strict gate used 119 of 128 indirect questions and no other linked examples. All eight indirect documents contributed a first-query gain. The untreated arithmetic questions remained unsolved, with native NLL 2.0799 versus 2.6189 under unconditional mixing. This helps explain why the strict policy can lower NLL while sacrificing some exact matches relative to unconditional mixing.

The single-key net score subtracts exact answers after removing evidence from intact exact answers on the same 40 bilingual probes. Stable declined all 240 probes across the six matched layouts. On the original layout it therefore preserved only four correct answers, against 40 for unconditional mixing. Treat layouts as interventions on 40 source documents. Do not count them as independent prompts.

## Partially identified effects on ordinary text

A positive change in natural text NLL indicates worse prediction than native scoring. For each length the panel consists of 256 documents, eight blocks and 256 scored target tokens per document. Each of four domains contributes 64 documents. There are 65,536 scored tokens and only 8,192 destinations affected by the mixture. All four changed slots can affect generation, but causal scoring of every slot uses its true earlier tokens. On the original universal mixture the following components add to the measured change, in nats per scored token.

| Length | Unsupported penalty | Supported change | Total change | Paired 95% interval |
|---|---:|---:|---:|---:|
| 4K | +0.015762 | −0.007926 | +0.007836 | [+0.003277, +0.011959] |
| 16K | +0.017500 | −0.011300 | +0.006201 | [+0.000118, +0.011491] |

The change at 16K minus the change at 4K was −0.001636 [−0.006112, +0.001673]. The absolute penalty on unsupported tokens was larger with the longer input. The aggregate gain on supported tokens also grew. Support means positive address mass on the target ID, however small. It does not imply a semantically valid source or a correct top proposal.

For gated variants the receipt preserves totals per document, without per-slot native losses. The [replay](text.py) verifies each original cap and suffix digest, total and matching mass, unsupported penalty, selected support count, touched slots, winners and document totals before calculating bounds. The next table reports deterministic **identification intervals** for the actual recorded panel, before resampling. Coverage gives accepted blocks among 2,048 and affected documents among 256. The bounds do not replace a direct causal score.

| Rule | 4K blocks / docs | 4K possible change | 16K blocks / docs | 16K possible change |
|---|---:|---:|---:|---:|
| Complete | 584 / 218 | [+0.002588, +0.016896] | 647 / 232 | [+0.000162, +0.018670] |
| Majority | 473 / 203 | [−0.000098, +0.013281] | 526 / 218 | [−0.002957, +0.014793] |
| Joint agreement | 36 / 32 | [−0.001071, +0.001280] | 36 / 34 | [−0.001843, +0.001252] |
| Expanded agreement | 42 / 37 | [−0.002083, +0.001250] | 53 / 46 | [−0.002440, +0.001600] |
| Stable | 8 / 7 | [−0.000511, +0.000268] | 10 / 9 | [−0.000518, +0.000379] |

Requiring complete proposals alone still incurs positive loss changes for both recorded panels. The strict rule touched only 0.39% and 0.49% of blocks. Its bounds on this fixed panel contain zero. Its low exposure to mistakes comes with near-total abstention. Sampling uncertainty also matters. The 95% bootstrap intervals for the complete-only lower endpoints extend from −0.001678 to +0.006479 at 4K and from −0.005626 to +0.005298 at 16K. Both include zero. The [replay receipt](evidence/cpu.json) reports marginal bounds and marginal document-bootstrap intervals for each endpoint separately, including the paired difference across lengths. Those intervals are descriptive. They provide no simultaneous confidence guarantee for the partially identified effect.

### Why bounds are possible

For active slot i, let M be its total address mass, A the sum on every source ID equal to the gold token, and L its unknown native causal NLL. The mixture weight is 1/2. Define

    U = −log(1 − (M − A)/2)
    k = A exp(U)/2
    d = U − c(k,L)
    c(k,L) = log(1 − k + k exp(L)).

The per-slot change d is exact at U whenever A is zero. Otherwise c is nonnegative and increasing in k. The receipt gives the full document sums D of d and B of native loss on active slots. The nonnegative reduction R = sum(U) − D must be shared by the accepted and rejected slots. The capacity of a subset is c(max k, B), defined as zero for an empty subset. This bounds the subset's total reduction because c is convex in nonnegative L and vanishes at zero. Concentrating the available native loss on the largest k gives an upper bound. For capacities C of accepted and F of rejected slots, the accepted change lies between

    sum(U accepted) − min(R,C)
    sum(U accepted) − max(0,R−F).

The [implementation](bounds.py) uses log space and complements. A document whose supported slots all lie on one side is point identified. Two hidden allocations of native losses can have the same recorded sum and different accepted totals. Generated tests cover this ambiguity, randomized known logits, extreme losses and the monotonicity of releasing or partitioning the native loss budget.

## Address, generation and failure checks

All 363 exact linked address proposals coincided with the 363 exact answers under unconditional mixing. The ungated mixture's 129 wins all had correct addresses. Its only lost answer had an incomplete proposal. The strict rule gained 23.24 percentage points [22.27, 24.22] on linked exact recovery and changed causal loss by −1.9336 [−2.2059, −1.7184] nats per answer token. These are paired 95% percentile intervals from 10,000 draws resampling whole documents within language and task at a single training seed. Every strict win changed the protected companion relative to the neural pair. This is an association with an auxiliary protected read. It does not isolate a decoder gain at fixed retrieval.

Initial top-1 counts changed from 325 to 380 under unconditional mixing and to 440 under the strict rule. On arithmetic alone the unconditional intervention reduced the initial count from 79 to 17. A correct initial top ID can still lead to an incorrect full answer. These records omit the first ID actually sampled by the reveal.

The erasure response tracks task structure closely. For every complete span proposal, exactly four of the 16 erasures changed at least one winner. All 119 accepted indirect answers had zero changes. The [generated controls](synthetic.py) use the public relay on both supplied pages without a private selector. Across 128 examples per family, strict accepted 28 correct indirect answers and zero direct or revised answers. It rejected all 128 false complete missing-link proposals and all 128 errors when an obsolete record had the longer match. An age swap made the latter records correct and the gate still rejected all of them. Two identical inputs with conflicting requirements force identical decisions under every rule. This behavior cannot establish general confidence calibration or missing-evidence detection.

## Cost, numerics and reproduction

The strict check evaluates 16 extra raw-ID relay passes per block, one for each erased token. There were 65,536 additional relay evaluations for natural text, 8,192 for linked questions and 3,840 for single-key variants. The two agreement controls share one extra companion evaluation per block. None of these switches reruns the neural checkpoint. Their accounting excludes the existing auxiliary protected index and pointer, which would require separate pricing before any serving comparison.

For stored answer scores the analytical first-token probability reconstructed from the native cross entropy differs from its measured mixed loss by at most 0.000182 nats. The measured answer ceiling residual under the stronger per-slot inequality is at most 0.000033 nats. A [generated 248,070-way example](numerical.py) reproduces an error of 0.000829 nats using FP32 normalization and less than 1e−9 in FP64. The post hoc numerical sanity limit of 0.001 nats never enters an inference decision. The exact switches preserve recorded scores. The generation contribution labeled supported change includes the small normalization residual. For ordinary text the upstream evaluator computes the change directly in FP64 from address mass and native loss.

The public receipt has SHA-256 `ec97c5df22a7bb6ab649f13914e433341d06c0078a600614b5e6cdaf42326bbc`. Its source section pins the frozen design, completion receipts, observer and readout weights. Public tests require no case data. The private replay requires the original authenticated development-only inputs and train-only selector. It never takes a neural checkpoint. Keep the input paths and case data in private storage.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -p no:cacheprovider experiments/icml2027/selector_stability/tests
python -m selector_stability --data "$DATA" --selector "$SELECTOR" \
    --text "$TEXT_RUN" --generation "$GENERATION_RUN" | sha256sum
```

All private outcomes stay with the original observer. The output contains only aggregate diagnostics. The tests check the internal consistency of the public record. Reconstructing a joint interval or the gate assignments requires the authenticated replay. No claim here extends beyond the development layouts and these trained weights.
