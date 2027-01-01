# Repeating the same gradient calculation

[Protocol](DESIGN.md) · [Isolated cases](../isolated_vjp/DESIGN.md)

Both paths requested deterministic algorithms, cuBLAS workspace :4096:8, and FP32 matrix precision highest. CUDA 12.9. All rows use generated operands. Each supported case ran three times per rank.

| Operator and mode | Backend seen | Ranks | Forward exact | Backward exact | Backward error / limit | Backward vs default, exact |
|---|---|---:|---:|---:|---:|---:|
| 128 | — | 8 | 8 | 8 | 0 | — |
| 129 | — | 8 | 8 | 8 | 0 | — |
| 257 | — | 8 | 8 | 8 | 0 | — |
| attention_carry default | cudnn | 8 | 8 | 0 | 2.46354 | — |
| attention_carry deterministic | efficient | 8 | 8 | 8 | 0 | 0 |
| attention_carry deterministic_math | decomposed | 8 | 8 | 8 | 0 | 0 |
| attention_carry math | decomposed | 8 | 8 | 8 | 0 | 0 |
| attention_initial default | cudnn | 8 | 8 | 0 | 3.66139 | — |
| attention_initial deterministic | efficient | 8 | 8 | 8 | 0 | 0 |
| attention_initial deterministic_math | decomposed | 8 | 8 | 8 | 0 | 0 |
| attention_initial math | decomposed | 8 | 8 | 8 | 0 | 0 |
| embedding | — | 8 | 8 | 8 | 0 | — |
| pages_repeated default | page_read | 8 | 8 | 8 | 0 | — |
| pages_repeated deterministic | page_read | 8 | 8 | 8 | 0 | 8 |
| pages_unique default | page_read | 8 | 8 | 8 | 0 | — |
| pages_unique deterministic | page_read | 8 | 8 | 8 | 0 | 8 |

The scan labels 128, 129 and 257 are prefix lengths in the recurrence. Exact counts give the number of ranks whose repeated outputs matched byte for byte. The final column compares the first repetition in each mode with the default. A difference between modes can be repeatable. These probes cannot establish the source of a previous full-model discrepancy.

## All five paired checks

| Comparison | Inventory | Exact | Elements | Different | Outside limit | Max error / limit | Largest error norm |
|---|---|---:|---:|---:|---:|---:|---:|
| Native restart vs native 2 | local | 8/8 | 1,604,216,344 | 0 | 0 | 0 | 0 |
| Native restart vs native 2 | preclip | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Native restart vs native 2 | clipped | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Native restart vs native 2 | weights | 1/1 | 200,795,843 | 0 | 0 | 0 | 0 |
| Native restart vs native 2 | moments | 1/1 | 401,054,323 | 0 | 0 | 0 | 0 |
| Candidate 1 vs native 1 | local | 8/8 | 1,604,216,344 | 0 | 0 | 0 | 0 |
| Candidate 1 vs native 1 | preclip | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Candidate 1 vs native 1 | clipped | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Candidate 1 vs native 1 | weights | 1/1 | 200,795,843 | 0 | 0 | 0 | 0 |
| Candidate 1 vs native 1 | moments | 1/1 | 401,054,323 | 0 | 0 | 0 | 0 |
| Candidate 2 vs native 2 | local | 8/8 | 1,604,216,344 | 0 | 0 | 0 | 0 |
| Candidate 2 vs native 2 | preclip | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Candidate 2 vs native 2 | clipped | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Candidate 2 vs native 2 | weights | 1/1 | 200,795,843 | 0 | 0 | 0 | 0 |
| Candidate 2 vs native 2 | moments | 1/1 | 401,054,323 | 0 | 0 | 0 | 0 |
| Candidate restart vs native 2 | local | 8/8 | 1,604,216,344 | 0 | 0 | 0 | 0 |
| Candidate restart vs native 2 | preclip | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Candidate restart vs native 2 | clipped | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Candidate restart vs native 2 | weights | 1/1 | 200,795,843 | 0 | 0 | 0 | 0 |
| Candidate restart vs native 2 | moments | 1/1 | 401,054,323 | 0 | 0 | 0 | 0 |
| Candidate restart vs candidate 2 | local | 8/8 | 1,604,216,344 | 0 | 0 | 0 | 0 |
| Candidate restart vs candidate 2 | preclip | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Candidate restart vs candidate 2 | clipped | 1/1 | 200,527,043 | 0 | 0 | 0 | 0 |
| Candidate restart vs candidate 2 | weights | 1/1 | 200,795,843 | 0 | 0 | 0 | 0 |
| Candidate restart vs candidate 2 | moments | 1/1 | 401,054,323 | 0 | 0 | 0 | 0 |

Local gradients are compared separately across eight independent first rows. For synchronized state a single complete copy per comparison suffices after exact replica agreement. The norm is the largest Euclidean error over those inventories. Different counts include changes in signed zero. Repeated observations and categories overlap. No optimizer step qualifies as training.
