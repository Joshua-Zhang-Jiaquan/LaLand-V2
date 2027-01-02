# A 16K lookup improves prediction with a 4K neural input

[Registered questions](../width_trial/DESIGN.md) · [Main tables](TABLES.md) · [Distance breakdown](SUPPLEMENT.md) · [Measurement definitions](DESIGN.md) · [Greedy mixture comparison](../mixture_transfer/GREEDY.md)

Keep the long lookup when reducing the neural input. **F2 with a 4K neural input and a 16K calibrated index scored 3.034984 nats.** The same reader with both inputs at 16K scored 3.040960. The simultaneous upper limit on the short path's loss penalty is 0.000325 nats, below the 0.01 threshold. Neither the small point advantage of the short path nor its advantage over native F2 makes it the best language model. The full contextual reader still leads the short path by **0.394745 nats**.

![History comparisons and previous occurrence distances](history.svg)

## What the paired experiment isolates

Use the flat F1 and F2 checkpoints trained separately with one and two queries. Both saw 10 billion positions with seed 42 and finished at step 11,778. The [frozen panel](../context_trial/DESIGN.md) shifts the existing development cut by 768 tokens. It has 16 English, 16 Chinese, 16 math and 16 QA texts. Each prompt contains 3,840 or 16,128 tokens, followed by the same final 256 targets. Reset all state at each crop. The index can keep the longer history when the model sees the short crop. For that combination the calibrated loss uses only the stored 4K probability of each accepted label. No 16K probability or unavailable greedy score enters it.

The table reports short minus long loss. Each interval is a simultaneous 95% interval across the 12 registered history contrasts. The individual and joint intervals both use 20,000 document resamples stratified by domain. The native, contextual and calibrated paths share the corresponding trained pointer.

| Input extended from 4K to 16K | F1 gain | F2 gain |
|---|---:|---:|
| Lookup with 4K neural input | +0.089102 [0.014264, 0.163939] | +0.085842 [0.012927, 0.158756] |
| Lookup with 16K neural input | +0.082926 [0.011397, 0.154456] | +0.079518 [0.009534, 0.149501] |
| Neural input with 16K calibrated lookup | −0.007290 [−0.013846, −0.000734] | −0.005975 [−0.012276, 0.000325] |
| Both inputs to the full contextual reader | +0.150754 [0.067774, 0.233733] | +0.152896 [0.071117, 0.234675] |

The first two rows support the longer lookup at either neural width on both checkpoints. The contextual comparison changes both inputs. A 4K neural model with this **contextual** reader and a 16K index remains unmeasured. F1 and F2 have different training histories. Only [disabling feedback at fixed weights](../refinement_trial/DESIGN.md) directly tests the extra F2 query at inference.

## What gained and what got worse

The F2 contextual reader reduced loss from 2.793136 to 2.640240. It corrected 698 predictions and broke 408. All four domains improved, with the largest change in Chinese (+0.300497 nats) and the smallest in math (+0.067259). Extending native F2 alone gave a mean gain of 0.000915 nats and three fewer correct answers. These native and domain splits are descriptive.

Of the contextual reader's 0.152896 gain, **0.067063** came from 946 targets whose last prior occurrence was over 4,096 positions away. Targets already visible inside the short crop contributed **0.101288**, and 24 repeats just across its boundary contributed 0.001990. The 1,240 targets unseen in the full prefix got worse by 0.230501 nats each, subtracting **0.017445** from the mean gain. The categories measure repeat distance after prediction and cannot identify what the model used. A plausible next test is to preserve probability for unseen outcomes while changing the distribution among repeated candidates.

## One proposed correction failed

The [offered-successor experiment](../offered_copy/DESIGN.md) changed how calibrated copy divides its existing probability among competing words using past realized and expected counts. It missed both criteria at F2 16K. It gained 0.000262 nats against ordinary calibrated copy [−0.000254, 0.000779] and lost 0.000288 against the observed-count control [−0.000921, 0.000345] in gain units. It fixed 34 predictions and broke 35 versus ordinary calibrated copy. Retain the simple calibrated rule. This small test concerns prior offers during the suffix. It cannot decide the value of a separately trained exposure model over the whole vocabulary.

## Cost and interpretation

[Serial CPU timings](../calibrated_latency/TABLES.md) on 16 development texts with 33 accepted tokens gave median prefill of 147.9 ms for the short model with full calibrated lookup and 598.7 ms for native 16K. The medians through release were 3.301 and 3.751 seconds. These are separate requests with a shorter suffix. The [offline capture clocks](SUPPLEMENT.md) include feature creation and multiple controls. The full contextual reference expands 16K decoder states and searches earlier positions. Its final shortlist does not bound the search. No H100 serving speed or natural 262K or 524K benefit follows from this measurement. The [bounded search experiment](../sketch_trial/DESIGN.md) has its own protocol.

## Replay

The private replay authenticated the checkpoints, ordered source and score digests, common accepted labels, native scores, calibrated counts and original F2 archive. Two independent reductions produced byte-identical [primary aggregates](result.json) and main tables. The [integer-product reference](../history_reference/README.md) scanned the visible prefix directly. The largest discrepancy across 131,072 calibrated values was about 2.24 × 10⁻¹⁴ nats. A separate frequency-weight calculation on the 64 texts reproduced the 12 joint history effects, four pointwise interactions and eight joint offer effects within 3 × 10⁻¹³ nats on the interval endpoints. The [profile](profile.json) records content digests, counts, decompositions, clocks and comparison errors. The replayed score arrays, labels and individual results stay private.

To check the public records and regenerate the tables and figure, run from `experiments/icml2027` with Python and NumPy.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m history_profile.report --check
python -B -m history_profile.figure | cmp - history_profile/history.svg
python -B -m history_profile.figure --html > laland-width.html
for group in width_trial history_reference history_profile; do
  python -B -m unittest discover -s "$group/tests" -v
done
```

The public check validates arithmetic, decisions, source identities and the connection to the [earlier F2 aggregate](../context_trial/result.json). Recomputing intervals requires the private paired arrays described in [the width reducer](../width_trial/README.md). No sealed set was opened.

| Aggregate | SHA-256 |
|---|---|
| Primary | `647c012e6f6ca1268935c1d136cbe5dd331f8b9eba857a50141176dde17c142c` |
| Profile | `a2aa668808954f494c0938ef07e54d978e70594a4ace838bfa06d8c882d3e95f` |
