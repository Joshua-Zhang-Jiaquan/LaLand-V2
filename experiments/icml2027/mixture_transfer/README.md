# One frozen F2 decoder with two probability readers

[All 39 comparisons](TABLES.md) · [Training-side choice](mix-choice.json) · [Development results](mix-primary.json) · [Head fingerprints](mix-heads.json) · [Original F2 replay](../context_trial/README.md)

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

## Evidence boundary

This is an analysis of assigned probabilities for a supplied sequence. The recorded true-word probabilities do not determine which word wins after mixing. The component accuracies cannot be averaged to estimate that result. Both heads still incur search and scoring work. No natural 524K claim, distant-evidence result, top-one improvement or end-to-end speedup follows. The other 172 development documents require a separate report. Sealed evaluations remain outside this work.

The source is METHOD's Relay10 transfer study. Its manifest digest is `96c30c5a094966456cc5a0cdafaa6151d36840b375a32c4412736f8833dee066`. All 15 recorded files matched the manifest. This directory preserves the three aggregate records, [probability rule](combine.py) and [selection procedure](mix_choice.py). The source weights and individual outcomes stay private.

The [aggregate audit](audit.py) reconstructs the training choice and all comparison identities. It checks the seven earlier reference means against the archived F2 reduction, recomputes the 39 mean differences and their four-domain averages, verifies document totals, and recomputes Holm adjustments and all decisions. The document-level bootstrap intervals and raw probabilities are reported values. The public aggregates alone cannot regenerate them.

Run from the experiment directory with NumPy, SciPy and pytest installed.

~~~bash
python -B -m pytest -q -p no:cacheprovider --import-mode=importlib mixture_transfer/tests
python -B -m mixture_transfer.audit | cmp - mixture_transfer/TABLES.md
python -B -m mixture_transfer.figure | cmp - mixture_transfer/weights.svg
python -B -m mixture_transfer.figure --html > mixture-weights.html
~~~
