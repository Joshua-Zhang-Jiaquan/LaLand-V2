# Attributing generated D2 tensor differences

This optional CPU replay reads two complete FP32 witnesses from the same
[arithmetic comparison](../generated_device/audit.py). It preserves the original
comparison direction and status. It cannot infer element errors from just the
digests or recover deleted scratch. In the original worker only n1, n2 and c2
can have saved tensors. Exact c2 matches may reuse n2. The other comparisons
would need a stream while the measured tensors are still available.

## Private replay

From `experiments/icml2027`, supply the original reference first. Both inputs
may be private paths, binary readers at the start of the witness, or iterables
of nonempty contiguous byte buffers. The caller binds both inventories to the
correct comparison, stage and rank. For a shared category use rank zero. For
`local` pair the same worker's gradients across the two runs.

```python
from witness_detail import compare

report = compare(
    reference_path, candidate_path,
    category="preclip",
    expected=reference_inventory,
    observed=candidate_inventory,
)
aggregate = report.public()
```

Use separate authenticated `sha256`, `tensors` and `elements` inventories.
The reference may also be its retained lowercase SHA-256 alone. The observed
inventory may be the complete result of the original comparator. In that case
the replay must match all eight fields, including the reference and both maxima.

A future caller can avoid a second saved file by streaming the current values
immediately after the original check. In this example `native` is the existing
`generated_device.compare` module and `result` is its unchanged comparison.

```python
report = compare(
    reference_path, (data for _, data in native._parts(items)),
    category=key, expected=reference_pin, observed=result,
)
assert result == report.comparison
```

The caller owns the stream and must keep tensors immutable until completion.
An additional traversal of device tensors requires another host transfer.
Run it outside measured updates and before freeing scratch. This package
imports only NumPy and the standard library. It does not invoke the worker,
authorize a run or change the original test.

## Interpretation

* Categories are `local`, `preclip`, `clipped`, `weights` and `moments`. The
  first three have bare D2 gradient names. The others use parameter or buffer
  prefixes and ordered AdamW moment pairs with a scalar step for each parameter.
* `report.comparison` contains the private original digest and comparison fields.
  `report.details` is keyed by private tensor name in witness order.
  `first_failure` and `worst_failure` here are zero-based flat offsets.
  `first_error` and `worst_error` give the corresponding absolute and normalized
  differences. These fields are null when every element passes.
* `report.summary` identifies the first and worst failing tensor by name.
  Worst means largest error divided by its allowed bound, with ties broken
  by first occurrence. Both maxima range over the entire inventory. A large
  absolute difference at a large reference may pass.
* Only `report.public()` is intended for aggregate review. It keeps category
  totals and opaque tags for the two failing tensors. Tags hash the base name
  with a fixed domain so the same parameter can be linked across categories.
  They are deterministic and can be resolved from the model's known names.
  No tensor names, positions, input hashes, paths or individual values are included.

Each finite element must satisfy
`abs(current - reference) <= 1e-5 + 0.002 * abs(reference)` in FP64. Count
violations before division. Byte differences count signed zeros separately.
L2 norms cover the reference, current values and difference. The relative
error divides the difference norm by the reference norm. With zero reference
it is zero for a zero difference and null otherwise. L2 reductions are
diagnostic and never decide the tolerance check.

## Limits and reproduction

Both hashes cover the complete original little-endian v1 bytes. The reader
requires identical ordered metadata, unique labels and nonempty finite
tensors. It rejects mismatched pins, missing or extra bytes and invalid
metadata even after a numerical failure. The D2 limits are 4,096 tensors,
2³¹ elements per inventory, 1,024 UTF-8 bytes per name and 64 dimensions.
Payload work uses chunks of at most 262,144 elements plus the producer's
current buffers. Retained detail scales with tensor count.

Private paths require an owned 0700 directory, no symlink components and a
single-link owned 0400 or 0600 regular file. A caller supplying streams
directly is responsible for equivalent access protections. Use trusted,
separately retained pins. The byte format alone cannot prove the source,
rank or training history.

Run the generated CPU checks from `experiments/icml2027` with

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s witness_detail/tests -v
```
