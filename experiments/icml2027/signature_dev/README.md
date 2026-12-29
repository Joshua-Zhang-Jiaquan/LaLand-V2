# Reconstruct a frozen block decision on generated answers

[Design](DESIGN.md) · [Model-side parent](../../../results/icml2027/screens/SHARED.md) · [Training-only fits](../../../results/icml2027/screens/SIGNATURE.md) · [Independent calculation](independent.py)

The reader compares four outcomes on one S17 protected pair. They use the trained neural head alone, always add the ID branch, switch it on with the affine classifier or switch it on with the overlap lookup. Both switches use the fits from the same training and calibration packets. The earlier affine experiment on another training set remains a separate historical reference.

The decision is made before a query from the pair, query tokens and completeness of the four proposals. For a given clean prefix it applies to every reveal. We can therefore use the entire saved answer, first token and causal score from the chosen arm. This comparison cannot reconstruct an interaction with earlier model-generated blocks. Development cases, model, threshold and outcomes remain fixed.

## Verification and reproduction

Set `DATA` to the verified root of the training packets and development panel. Supply the selector and both independently sealed private [signature fits](../signature_gate/README.md), plus the two original complete [CPU run directories](../shared_dev/README.md) of the requested family in `NATIVE` and `PROTECTED`. Use the repository root and a fresh owner-only output directory outside the repository and inputs.

```bash
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
KIND=generation
PAIRED=c0b200d264ef302eb4fe0ecbd498e6c467655c418eb33d6d13123449dfc1d30c
SOURCE=5e2e1f85af52f5c0e141fae0e25e0d9ae9ea393873b6696660d2946bc9594e92
test "$(python -m signature_dev.worker "$KIND" --paired-sha256 "$PAIRED" --identity)" = "$SOURCE" || exit 1
for run in a b
do
  python -m signature_dev.worker "$KIND" --paired-sha256 "$PAIRED" --expected "$SOURCE" \
    --data "$DATA" --selector "$SELECTOR" --gate-a "$GATE_A" --gate-b "$GATE_B" \
    --native "$NATIVE" --protected "$PROTECTED" --out "$PRIVATE/$KIND-$run.json" || exit 1
done
cmp "$PRIVATE/$KIND-a.json" "$PRIVATE/$KIND-b.json"
python -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/icml2027/signature_dev/tests
```

Never upload keys, decisions, document identifiers, tokens, prompts, checkpoint files or private run directories. Both results are conditional on the previously examined development panel. No threshold, training recipe, GPU job or arm selection changes.

## Generated answers

**The lookup recovered 66 additional linked answers.** Sixty-four of those gains were on related-key questions and two on updates. It fixed none of the original single-key failures. The ordinary language-loss condition remains open. [Aggregate](generation.json) · [Public checks](public.py)

All four arms use the same protected pair. Results cover 32 development documents with 16 linked questions each, balanced across two languages and four tasks. The extra copy reader sees the same pages as the neural reader. Exact counts refer to model-generated answers. The NLL column averages the conditional loss over answer tokens using clean earlier tokens.

| Copy policy | Blocks enabled / 512 | Exact / 512 | First token correct / 512 | Answer NLL |
|---|---:|---:|---:|---:|
| Neural alone | 0 | 210 | 321 | 2.48392 |
| Always | 512 | 363 | 380 | 1.23438 |
| Affine | 0 | 210 | 321 | 2.48392 |
| Lookup | 144 | 276 | 380 | 1.81734 |

The primary contrast, lookup minus affine, was **+12.89 percentage points** in exact recovery [10.55, 15.43]. The affine rule never activated, so the contrast with neural alone is identical. Against always mixing the lookup gave up 16.99 points [13.87, 20.12]. It won one question and lost 88 in that comparison. The answer NLL changes were −0.66658 nats per answer token [−0.81237, −0.53748] versus neural and +0.58296 [0.44123, 0.71583] versus always. Equal first-token totals on the two stronger arms concealed a gap of 87 complete answers.

| Task | Neural or affine | Always | Lookup | Accepted by lookup |
|---|---:|---:|---:|---:|
| Span | 97 | 124 | 97 | 40 |
| Related key | 0 | 119 | 64 | 64 |
| Math | 0 | 0 | 0 | 0 |
| Update | 113 | 120 | 115 | 40 |

Each task has 128 questions. Of 507 complete four-slot proposals, 444 had a signature present in training. The table accepted 144 from 16 patterns. All 144 proposed the correct scored IDs. This is address accuracy on selected development cases. The extra 66 exact answers measure their realized contribution to generation over the neural reader, with zero regressions. The first question in each document improved from 13/32 to 18/32. Across all questions, gains were 30/256 English [9.77, 14.45 percentage points] and 36/256 Chinese [9.77, 18.75]. The intervals use 10,000 shared document resamples stratified by language and task. The task and language cuts are descriptive.

## Single-key presentations

| Presentation | Neural or affine | Always | Lookup | Accepted by lookup |
|---|---:|---:|---:|---:|
| Original | 4 | 40 | 4 | 0 |
| Evidence removed | 0 | 0 | 0 | 0 |
| Latest value | 4 | 40 | 31 | 30 |
| Unrelated key | 1 | 40 | 1 | 0 |
| Shifted source | 0 | 40 | 0 | 0 |
| Earlier query | 4 | 40 | 4 | 0 |

These six views share the same 40 cases. The table accepted 30 latest-value proposals from four signatures and no other view. All 30 selected address tuples were correct on the scored IDs. Exact recovery increased by 27 on that view. Across all 240 presentations there were 205 complete proposals, 82 of which were on seen signatures. Original minus evidence-removed recovery stayed at 4/40, one English and three Chinese. Always mixing reached 40/40 net. The narrow pattern support and the [placement sensitivity](../position_control/README.md) limit any inference about novel layouts.

## Decision

The two generation conditions passed. The lookup improved linked exact recovery relative to both required controls, and single-key net recovery held steady. A positive overall decision also needs a verified upper bound on ordinary-text damage at both lengths. The controls used clean teacher-forced history between queries. These 16K development examples cannot establish a stronger general language model or long-context transfer.

The two offline replays matched byte for byte at SHA-256 `411b199bd935257cc879839c435e3d2da9d7579a311f4ecc7c176b0e1aa060a5`. Both recomputed the original shared-reader results and verified all 752 decisions from the serialized classifiers, paired changes and the primary bootstrap interval by an independent path. The 30 CPU checks include rejection of an invalid synthetic trial with unequal answer widths. Run `python -m signature_dev.public` to reconcile the released generation figures without loading any cases.
