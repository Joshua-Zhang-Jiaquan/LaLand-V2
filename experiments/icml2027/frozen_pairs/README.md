# Frozen value pairs from the generated P2 comparison

This private CPU capture uses the final plain [P2 fit](../equality_probe/DESIGN.md)
from the [edit signal study](../edit_signal/run.py). It produces two views of
each retrieved page for a later readout. No head is trained here. The cases
come entirely from the original synthetic generators and have no standing in
language evaluation or model selection.

## Reproduce the capture

Use the original private JSON fit witness from the P2 row in
[the published report](../equality_probe/result.json). Set `FIT` to its
canonical absolute path and `NEW` to a new absolute directory under an
existing private parent. From `experiments/icml2027` run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s frozen_pairs/tests -v
python -B -m frozen_pairs.capture --source "$FIT" --out "$NEW" \
    --sha256 0acc0cd1cf34889f40eebfc0f6b2df784bb34a27bb6b392b44fa47d75a951049
```

The command prints the SHA-256 of `manifest.json` only after readback. Keep
that digest separately from the directory. The manifest binds the public
result, the original generated inventories, the software version, the initial
and final state signatures, source bytes, audit results and four file digests.
The caller authenticates the command and its reported digest. A newly computed
digest from an untrusted directory would only attest to its current contents.

The original single-threaded fit runs once. All 192 losses, gradient norms,
misses and both weight signatures must replay. We strictly load a cloned
in-memory state dictionary into a fresh initialized P2, check the nonpersistent
buffers separately and freeze both models. No checkpoint is serialized.

## Array order and labels

```python
from frozen_pairs import load, SPLITS

data = load(root, expected_manifest_sha256)
x = data["pooled"][SPLITS["fit"]]
y = data["labels"][SPLITS["fit"]]
```

The loader returns immutable NumPy arrays from an owned 0700 directory with
four 0600 NPY files and a 0600 manifest. It checks against a fixed header
before decoding bytes. It never loads pickle data.

| Name | Shape | Contents |
|---|---|---|
| raw | 1152 × 2 × 16 × 16 | FP32 writer values in original page, token and head order |
| pooled | 1152 × 2 × 16 | FP32 normalized page vectors at answer slot zero |
| bits | 1152 × 2 | uint8 observed bits in the same page order as the features |
| labels | 1152 | uint8 equality, one for token 91 or zero for token 90 |

| Split | Row range | Order of quartets |
|---|---|---|
| fit | [0, 768) | Updates 1–192, all read after the final update |
| short | [768, 864) | 24 families in order at 640 prefix positions |
| long | [864, 960) | The same 24 family indices at 1,280 positions |
| binding | [960, 1152) | 12 layouts, then four queries per layout |

Every quartet executes in its original permutation. Output rows are restored
to 00, 01, 10, 11. For fit, short and long the canonical bits denote pages
0 and 18. For binding they denote the two queried keys in query order.
The original binding archive index is the canonical row XOR the query index.
The two feature axes retain the actual ordered selection, so `bits` can be
reversed relative to the canonical bit order. Labels and page bits are
scored separately after all features are fixed. Row number, quartet order,
layout and labels must stay outside feature inputs. Canonical row order alone
reveals the answer.

## Validation

The restored reader uses the complete ordinary input with copy disabled, no
teacher, no forcing and no labels. The capture takes all 16 values per valid
selected page. It reuses the [original comparison](../page_comparison/reader.py)
to observe both sides after separate within-page softmax and RMS normalization,
before combination or projection. No edited offset is singled out for either
feature. The requested prediction slot is always zero.

For every quartet we compare the ordinary reader's full input archive,
ordered selections and final selected values with the capture. The intact
logits must agree exactly. Invalid or unexpected selections stop the capture.
No expected page is substituted. All 192 available intact and memory-off
score records across the three evaluation splits must replay. The memory-off
bank must be zero and the corresponding logits within each quartet must agree
to 0.00002. Reversing execution order or changing the current and future IDs
must preserve ordered addresses. The same tolerance applies to changes in
logits and permutation error. Current and future mutations must leave both
feature arrays exactly unchanged.
