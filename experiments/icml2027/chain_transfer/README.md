# When should a second page influence copying?

This is a CPU address experiment on four **training** packets. The task is to identify the next IDs from past tokens using the [synthetic reader](../chain_pointer/README.md) and a [protected route](../bridge_probe/CONDITIONAL.md). A successful address sequence need not survive competition with a language model or conditional generation. No training checkpoint was changed.

## Diagnosis

On three packets, the [unmodified synthetic reader](evidence/relay-training.json) finds 10,958 of 12,256 linked answers using a second page. Its single-page control finds two. But the extra page can make a misleading connection. Whole-span recovery goes from 18,939 to 1,438 out of 19,744. A copy-only reader cannot in general compute an arithmetic result.

A 17-coefficient selector chooses the support once, before reading. Its inputs are overlap counts for lengths one through four and a longest common run for each of three comparisons, plus relative page order. A negative or zero logit withholds the second page. The first page is always preserved. Routing, page contents and the 1,030 synthetic reader parameters are fixed. The inference interface has no task, label, query size or answer length. The offline fitting objective uses whole-answer correctness only on disagreements in the first packet. There were 4,046 pair-only wins, 5,581 first-only wins and 6,757 ties. The ridge penalty is 0.001. There was no search over its value.

## Training-only results

Each row covers 16,384 queries. The last column credits a correct answer from either fixed branch, using the answer to decide. It is an oracle upper bound for this choice.

| Packet | First only | Both | Selected | Either |
|---|---:|---:|---:|---:|
| Fit | 7,964 | 6,429 | 11,993 | 12,010 |
| Early | 8,236 | 6,445 | 12,468 | 12,478 |
| Late | 8,259 | 6,541 | 12,518 | 12,530 |
| Additional | 8,293 | 6,484 | 12,505 | 12,510 |

Early and late packets informed the initial diagnosis. The additional training packet was pinned separately. On that packet the selector recovered 6,396/6,592 spans, 2,398/2,448 updates, 3,711/4,080 linked answers and 0/3,264 arithmetic answers. Relative to first-only it gained 4,216 and lost four. These are templated tasks with repeated queries in the same documents. They support no inference about natural language, independent test examples, greater context lengths or production quality.

The [four-packet aggregate](evidence/gated-training.json) and the private selector reproduced byte for byte on a second fit. The [additional-packet audit](evidence/audit.json) reused verified input routing and the frozen reader. It independently extended matches from their starts, pooled equal IDs in double precision and recomputed every aggregate, including the first query in each document. No learned weights or individual examples are distributed here.

## Reproduction

Use the repository root, the original CPU environment, the verified training store and an unused private output directory. The loader accepts only the pinned training packets. Keep all fitted coefficients and private inputs outside the repository.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q experiments/icml2027/{chain_pointer,chain_transfer}
python -m chain_transfer.training --training-root "$TRAIN" --out "$PRIVATE/baseline.json"
python -m chain_transfer.gated_training --training-root "$TRAIN" --out "$PRIVATE/selector"
python -m chain_transfer.audit --training-root "$TRAIN" --run "$PRIVATE/selector"
```

## Next development comparison

Before scoring, fix a half-strength ID mixture on S17 at update 512. Use its unchanged lexical neural read. A separate CPU raw-ID index forms the protected pair and applies the frozen choice on each committed prefix. The additional index and address work must be priced before any serving claim. For each token let A be the sum of address weights on matching IDs and M the total address mass. The predicted probability is (1 − 0.5 M) times the native probability plus 0.5 A. Uninformed slots have M = 0. No per-domain threshold or answer mask is permitted.

Measure the paired causal NLL change over the same final 256 tokens at 4,096 and 16,384 positions in each of 64 development documents per domain. Report equal-weight domain means, missing-support penalties, and paired 95% intervals from 10,000 document draws within domain. Keep CPU BF16 scores paired on CPU. Check linked, updated, arithmetic and single-key addresses separately from native and mixed generation. Treat this as a post hoc diagnostic outside the registered screens. A positive result cannot promote a model or unlock confirmation.
