# One frozen F2 decoder with two probability readers

[Greedy comparison](GREEDY.md) · [All 39 comparisons](TABLES.md) · [Training-side choice](mix-choice.json) · [Development results](mix-primary.json) · [Head fingerprints](mix-heads.json) · [Original F2 replay](../context_trial/README.md)

**Working language candidate.** Transfer the 46,338-parameter Credit reader from Relay9 step 4,096 to the original F2 checkpoint at step 11,778. Use the contextual and Credit distributions on the **same** accepted prefix and decoder states. Give the contextual reader three quarters of the probability and Credit one quarter. The reported loss is **2.622000 nats** over 16,384 predictions. The frozen contextual baseline scored 2.640240 and the transferred Credit reader alone scored 2.722019.

![Weight choice and gains by domain](weights.svg)

## What improved

The mixture reduced loss against contextual alone by **0.018240 nats** per target, a 0.69% reduction in mean loss. The paired pointwise 95% interval is [0.012272, 0.025311]. It won on 55 of 64 documents. Omitting its strongest document left a gain of 0.016246 nats. All four domain means improved. The result satisfies the stated 0.01-nat threshold against each component.

The advantage does not single out a precise setting. Nine alternatives remained unresolved under the study rule. The 37.5% Credit setting had lower development loss by 0.000478 nats. Its interval includes zero. The strongest adaptive weight also remains close. Retain the preselected mixture. Several alternative training heads combined with contextual are within 0.005 nats. A preference for the pair over its components does not establish that the Credit update itself is essential.

## What was compared

1. The method team evaluated 137 choices on 48 training-side histories with 512 targets each and an earlier F2 decoder at step 8,834. The alternatives include either exit of four trained readers, seven constant weights and nine causal adaptive rules per exit, plus contextual alone. The fixed 25% Credit combination scored 3.600582 versus 3.610513 for contextual on those histories.
2. Before scoring on the later F2 decoder, the team froze the choice and the list of comparisons. The primary panel uses the final 256 outcomes from each of 64 reused 16K documents. It compares 28 retained predictions on matched inputs. These data also informed the trained readers' learning-rate decisions. They cannot serve as a fresh benchmark.
3. Each forecast mixes probabilities before taking the negative logarithm. For true-token losses `a` and `b`, the mixture loss is `-log(0.75 exp(-a) + 0.25 exp(-b))`. A single neural pass can supply both readers. This experiment transferred the sparse head without transferring its decoder updates. Its results differ from those of the [jointly trained model](../../../results/icml2027/cycle-four/relay9-4096/README.md).
4. The source reports 20,000 within-domain document bootstrap draws for pointwise intervals and 100,000 shared sign flips for two-sided tests. Holm adjustment covers the 39 comparisons. Multiply those probabilities by two for the two planned groups, capping at one. Against contextual alone the adjusted value is 0.000780. A positive result requires at least 0.01 nats gain, positive interval lower limit and adjusted probability below 0.05. Very small differences can fail the size requirement even when statistically detectable.

## What remains at fixed mixture weight

![Fixed-weight comparison with pointwise intervals](fixed.svg)

The [follow-up](MIXTURE_CHECK.md) uses the same F2 states for all four transferred heads, always at 25%. [All 18 paired comparisons](FIXED.md) use the same 64 documents. With Plain after two reads the mixture already scores **2.624100**. Switching from Plain to Credit saves **0.002100** nats [0.000751, 0.003533], adjusted p = 0.008900. Thus Plain preserves 88.5% of the observed 0.018240 improvement over contextual. That number is descriptive. It is sensitive to the chosen comparator.

Within Credit, going from the first to the second external read saves **0.005523** nats [0.003851, 0.007354]. All four heads improve on the second read. Credit has a lower mean loss than every other final blend in every domain. None of its increments over the other blends reaches 0.01 nats. These comparisons do not isolate a change of query address, and they do not intervene on F2's internal second read.

The [source aggregate](mix-fixed-primary.json) comes from a second calculation using the archived probabilities. The [fixed-weight audit](fixed.py) checks all 16 means, 18 contrasts, four domain identities per contrast, effect thresholds and multiplicity adjustments. Eight unadjusted comparisons, including the pointwise intervals and document counts, exactly match the corresponding earlier results. The revised adjusted p for contextual is 0.000360 because this follow-up has 18 comparisons instead of 39. Keep both families. Neither is independent replication. The source program `mix_fixed.py` had SHA-256 `20544bd88aa16537d2a328e47ef9b31b4aa2b01c1006607b0039b9e5a7171a39`.

## Greedy predictions on the same text

The [second comparison](GREEDY.md) reconstructs the mixture over its complete support before choosing a word. The selected blend predicted **8,340 of 16,384 tokens correctly**. Contextual alone got 8,252 right. The blend corrected 195 errors and introduced 107 for a net increase of **0.537 percentage points** [0.342, 0.739]. Forty-one texts improved, 11 tied and 12 declined. The adjusted p value is 0.00036. The difference from the Plain blend is just 26 tokens and misses the adjusted criterion. This supports the combination on these texts. It leaves the choice of head open.

The [public verifier](greedy.py) checks the 16 forecasts, 18 paired correctness tables and both 18-comparison adjustments against the [aggregate](mix-dense-primary.json). It reproduces the earlier fixed-weight mean losses to within 4.18 × 10⁻¹⁰ nats. The underlying document intervals and raw sign tests require private records.

## Evidence boundary

Each prediction conditions on the accepted sequence. The two readers still incur search and scoring costs. The experiment cannot establish free generation quality, natural 524K performance, dependence on distant evidence or an end-to-end speedup. The other 172 development documents require a separate report. Sealed evaluations remain outside this work.

The source is METHOD's Relay10 transfer study. Its manifest digest is `96c30c5a094966456cc5a0cdafaa6151d36840b375a32c4412736f8833dee066`. All 15 recorded files matched the manifest. This directory preserves the three aggregate records, [probability rule](combine.py) and [selection procedure](mix_choice.py). The source weights and individual outcomes stay private.

The [aggregate audit](audit.py) reconstructs the training choice and all comparison identities. It checks the seven earlier reference means against the archived F2 reduction, recomputes the 39 mean differences and their four-domain averages, verifies document totals, and recomputes Holm adjustments and all decisions. The document-level bootstrap intervals and raw probabilities are reported values. The public aggregates alone cannot regenerate them.

Run from the experiment directory with NumPy, SciPy and pytest installed.

~~~bash
python -B -m pytest -q -p no:cacheprovider --import-mode=importlib mixture_transfer/tests
python -B -m mixture_transfer.audit | cmp - mixture_transfer/TABLES.md
python -B -m mixture_transfer.fixed | cmp - mixture_transfer/FIXED.md
python -B -m mixture_transfer.fixed_figure | cmp - mixture_transfer/fixed.svg
python -B -m mixture_transfer.fixed_figure --html > fixed-weights.html
python -B -m mixture_transfer.figure | cmp - mixture_transfer/weights.svg
python -B -m mixture_transfer.figure --html > mixture-weights.html
~~~
