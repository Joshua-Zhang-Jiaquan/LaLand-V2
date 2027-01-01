# Matched page coupling for P1 and P2

**[Results](TABLES.md)** · [Aggregate](result.json)

All six students retrieved both requested pages on all 192 questions
in each view. Each achieved 96/192 greedy answers and zero complete
layouts on split positions. P2 Joint loss was 0.693222 nats, compared
with 0.693197 for Native and 0.693409 for Marginal. P1 Joint reduced
loss slightly relative to both controls. No student passed the whole
layout test.

The result concerns 192 updates on small generated sequences. A
[separate frozen classifier](../value_contrast/TABLES.md) could recover
the familiar distinction from value vectors. That classifier uses the
training quartet structure directly and a different writer fit. Its
score cannot be attributed to the end-to-end reader or to the loop.

The P2 Joint and P1 Marginal measurements each resumed from verified
fitted weights after the CPU memory guard interrupted evaluation.
Both finished the same required panels. Two reductions of the complete
six-run archive produced identical results. Verify the report with

```sh
python -BS -m soft_pairs.table soft_pairs/result.json --sha256 1043c7281ae8501086d1724ca424362fc53230bacd79ceaf5c4f3230952874af | cmp - soft_pairs/TABLES.md
```

The [registered study](DESIGN.md) fits six small CPU models on generated
quartets. Native keeps the original decoder. Joint and marginal each add
1,280 parameters and the same 256 pair scores on the two retrieved pages.
Marginal replaces the joint distribution by the product of its two marginals.
It can still use both pages. The readout uses all 96 vocabulary logits.

## Public replay

From `experiments/icml2027`, set `RESULT_PIN` to the independently witnessed
aggregate SHA-256. These commands require only Python 3.11 and the checkout.

```bash
python -BS -m unittest discover -s soft_pairs/tests -p test_summary.py
python -BS -m soft_pairs.table soft_pairs/result.json --sha256 "$RESULT_PIN"
```

The public verifier checks the protocol, reviewed source snapshot, receipt
structure, coverage, controls, score arithmetic, interval consistency and
both decisions. It reconstructs the six index digests from anonymous file
commitments. Reproducing per-layout losses, individual hits and the 10,000
paired draws requires the private run directories.

## Private reduction

Use the absolute, private directories from [run.py](run.py). In each of
the two arrays below order the entries by P1 then P2, and within each
student by native, marginal, joint. Use the independently saved receipt
from each run, which authenticates that directory's `index.json`. Use
a separate output path for replay. The reducer imports NumPy only for
the shared percentile bootstrap.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
dirs=("$P1_NATIVE" "$P1_MARGINAL" "$P1_JOINT" "$P2_NATIVE" "$P2_MARGINAL" "$P2_JOINT")
pins=("$N1_PIN" "$M1_PIN" "$J1_PIN" "$N2_PIN" "$M2_PIN" "$J2_PIN")
python -B -m soft_pairs.summary --inputs "${dirs[@]}" --sha256 "${pins[@]}" > "$REPLAY"
cmp "$REPLAY" soft_pairs/result.json
```

The reducer checks all six index and fit records, streams SHA-256 over the
six opaque weight files without deserializing them, and verifies 45 score
files. It checks the shared augmented initialization, native reference,
first losses within student, all 192 trace records per fit and every
[generated quartet](../scattered_values/README.md). It retains all misses
and checks that the same query has matching hit flags across fits with
memory enabled. It recomputes each no-memory logit range in FP32. Future
mutation and permutation checks bind the recorded maxima on the first
quartet per intact panel. Those alternative logits are absent from the
receipts. The runner checks tensor signatures on load. File hashes alone
cannot repeat that check or independently prove how a run was executed.

In the matching CPU model environment, exercise the separate layer and
gradient controls with `python -B -m unittest discover -s soft_pairs/tests
-p test_layer.py` using the project import path. Those checks are separate
from aggregate verification. Keep raw histories, logits, weights and private
paths outside the repository.

## Interpretation

P2 on split offsets is primary. Positive paired loss gains favor the second
fit. Native and marginal must each have strictly higher loss than joint at
the lower interval bound, and joint must solve more complete layouts than
either one. P1 repeats the same rule descriptively. The additional P1 minus
P2 contrasts address the extra transition. Fixed-weight comparisons on
split subtract intact NLL from the intervened NLL. They change inference
without fitting another model.

The bootstrap draws whole layouts with shared PCG64 seed 42. Each layout
contains four assignments and four queries. The five views reuse those
layouts. Intervals omit training variation and selection across experiments.
No result on this generated exercise establishes language-model gains,
long-context scaling or served latency.
