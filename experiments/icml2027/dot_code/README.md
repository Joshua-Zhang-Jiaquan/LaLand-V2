# Keep an address for each older event

[Protocol and decisions](DESIGN.md) · [Codec](codec.py) · [Storage calculation](BUDGET.md) · [Paired analysis](report.py)

A single event can predict a later word even when its neighbors are
unrelated. [Grouping 32 events](../archive_report/README.md) into one
key lost a measurable part of the language-model improvement. This
experiment keeps a 40-byte address for each event, plus one byte for
how surprising its token was when written.

C2 uses 160 principal directions at two bits each. It needs 503,808
bytes per earlier archive and a 416,648-byte shared projection and
quantizer. The earlier grouping needs 506,880 bytes per archive. For
one request, the new code uses **more** space than grouping after
including its book. Sharing it across 136 simultaneous archives would
cover that difference in array payload. The [budget](BUDGET.md)
distinguishes writing, querying, table construction and lookup. The
current implementation scans earlier positions for every query.

## Result on the reused development histories

[All 13 contrasts](TABLES.md) · [Training receipt](training.json) · [Aggregate result](result.json)

**Keep Q as the quality reference.** Compressing the older keys helped
relative to removing them, but left a measurable gap to the original
scores. Each of the 64 F2 histories contributed its last 256 tokens.
The mean NLL is in nats per token.

| Reader | Mean NLL | Greedy correct |
|---|---:|---:|
| Local keys only (RL) | 2.778280 | 8,106 |
| Grouped older keys (Cluster) | 2.688747 | 8,171 |
| Two bits per coordinate (C2) | 2.683571 | 8,175 |
| Exact projection (Z) | 2.663009 | 8,230 |
| Exact dot products (Q) | 2.639160 | 8,258 |
| Full aligned archive (RA) | 2.637665 | 8,266 |

C2 gained 0.09471 over RL. Rotating the code addresses cost 0.01328.
Its advantage of 0.00518 over Cluster was unresolved. Against Q the
0.04441 loss split between projection (0.02385) and quantization
(0.02056). Even exact projected keys left a mean gap larger than the
0.020 tolerance for the full code. Rescaling recovered 0.00533.
Neither retention check passed. Every older event still enters a read.

The 192-prompt fit reproduced twice. Two passes over all 64 histories
and seven input edits gave identical records. All six prior controls
are present for each intact history. The edit check uses the five
available short-window controls because the archived edits lack R16.
An initial check requested R16 on those edits and stopped. Correcting
that lookup left all intact comparisons and the seven new paths
unchanged. The maximum dense-product discrepancy was 1.20 × 10⁻⁷ or
less. Prefix forecasts agreed within 3.56 × 10⁻¹⁵ nats on 49 checks.
An independent reduction reproduced all simultaneous limits within
2.78 × 10⁻¹⁷. The aggregate includes process timings from the observed
runs. These include evaluation work and cannot establish serving speed.

These exploratory results use familiar histories. They support keeping
some older address information. They do not establish a memory or
throughput advantage at long context.

## Running the experiment

From the experiment directory, use the same environment as
[the earlier archive](../archive_read/README.md). The training and
development stages use separate input sets. Authenticate the exact
fitting and development order and the pre-emission row alignment
before calling the following functions.

~~~python
import numpy as np
import archive_read
import dot_code
from dot_code import codec, report

# training_states yields the 192 authenticated training state tapes.
sample = np.stack([dot_code.sample(x) for x in training_states])
assert sample.shape == (192, 128, 640)
books = codec.fit(sample.reshape(-1, 640))
~~~

Rebuild these parameters independently, verify the arrays and bind their
digests to the fit inputs. For development, use the frozen interfaces
from the paired archive study. The earlier states have shape (12288, 640)
and the recent ones (4096, 640), expanded to FP32. The accepted IDs
passed to the writer end before the recent crop begins.

~~~python
past = archive_read.write(earlier, accepted, matrices, transfer.addr.surprise)
store = dot_code.close(books, "C2", earlier, past)
reader = dot_code.Reader(transfer, parent, recent, store, matrices)
~~~

Pass the reader's `build` and `evidence` hooks to the prior evaluation
without making the earlier state tape available to the read. Repeat for
all seven new paths. Verify exact pairing to the six archived controls.
With verified 64 × 256 loss and hit matrices and the independent
post-scoring occurrence labels, the following call produces the full
report.

~~~python
summary = report.summarize(losses, hits, membership)
print(report.render(summary), end="")
~~~

## Generated checks

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -s dot_code/tests -v
python -B -c 'from dot_code.budget import render; print(render(), end="")' | cmp - dot_code/BUDGET.md
~~~

The independent oracle uses direct SVD, rank groups and dense decoded
keys. It exercises all 256 possible byte values at each position.
Separate tests cover ties, invalid shapes, prefix sampling, changes in
event alignment, adapter binding and a second calculation of the
joint confidence intervals. Model quality remains unmeasured at
registration.
