# Compact old prediction keys

Pass an already closed prefix to `pack(hidden, surprise, mode)`. The inputs are finite NumPy float32 arrays shaped `[T, 640]` and `[T]`, with surprise in `[0, 16]`. T must be a positive multiple of 128. The caller supplies the cutoff and keeps any newer positions separate. The packer reads no IDs or labels.

| Mode | Centers | Selectors | Array bytes at T = 12,288 |
|---|---:|---:|---:|
| `time` | Four chronological groups of 32 per page | T/4 | 506,880 |
| `cluster` | Four balanced groups of 32 per page | T/4 | 506,880 |
| `global` | One mean of the entire closed prefix | 0 | 13,568 |
| `zero` | One all-zero vector | 0 | 13,568 |

`cluster` starts with the earliest row farthest from the group mean by squared distance. It projects rows onto that row minus the mean, sorts ascending with chronological ties and halves the group. It reassigns once along the high mean minus the low mean. Each final half is split the same way. Groups follow low-low, low-high, high-low and high-high order. Both page modes are independent across closed pages. The global control must be recomputed if the cutoff changes.

The returned `Packed(centers, selectors, confidence)` has three arrays. Centers are BF16 words stored as uint16 `[K,640]`. FP64 sums follow chronological order for means and increasing feature order for squared distances and projections. Means pass through FP32 before BF16 nearest-even rounding. Values that round to infinity are rejected. Each selector byte holds four local indices from the least significant pair upward. Confidence is uint8 `[T]` from FP64 nearest-even rounding of `surprise * 255 / 16`. The mode stays with the caller. `payload_bytes(T, mode)` counts just the arrays and requires no allocation.

```python
from archive_pack import pack, unpack, validate

packed = pack(hidden, surprise, "cluster")
validate(packed, "cluster")
centers, index, decoded = unpack(packed)
# centers[index[i]] is the representative for old position i.
```

`unpack` returns float32 centers, absolute int32 indices `[T]` and float32 surprise `[T]` decoded via FP64 multiplication by 16 and division by 255. It checks shapes, dtypes, finite centers and per-page counts. `validate(packed, mode=None)` raises `ValueError` on malformed payloads. Passing an explicit mode also checks the expected layout, chronological assignments for `time` and a canonical zero center for `zero`. Structural checks cannot detect every balanced permutation or valid byte change. Preserve a separate digest for integrity checks.

Run the generated NumPy tests from the repository root.

```bash
PYTHONPATH=experiments/icml2027 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -B -m unittest discover -s experiments/icml2027/archive_pack/tests -v
```
