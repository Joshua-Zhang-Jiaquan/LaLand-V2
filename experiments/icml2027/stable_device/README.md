# Rechecking D2 under one numerical policy

[Protocol](DESIGN.md) · [First result](../diagnostic_summary/TABLES.md) · [Accounting](../stable_account/README.md) · [Isolated probes](../isolated_vjp/README.md)

The first [hardware comparison](../generated_device/README.md) failed despite agreement in the first scalar objective. The two restarts passed within tolerance and changed some gradient bits. This motivates testing whether the two implementations agree under stricter repeatability settings. The result cannot establish where the original failures arose. Nothing in this directory schedules a worker.

## What changes

Both paths require [deterministic algorithms](settings.py), an explicit cuBLAS workspace, deterministic cuDNN, deterministic fill and the same BF16 autocast. No scan, sparse read, vocabulary edge, loss, row order, gradient clipping threshold, optimizer or comparison limit changes. The [rank](rank.py) checks the policy before and after the trajectory. It also checks that the generated probes leave random states unchanged. Unsupported required operations abort the check. The deterministic policy can change reduction order, memory traffic and speed.

Before the first optimizer update the [isolated study](../isolated_vjp/DESIGN.md) compares repeated local attention and page-gradient calculations. Prefix scans use 128, 129 and 257 rows. The embedding control uses 4,096 input IDs, 128 copies of one extra ID and a small generated table. All strict default-backend repeats must match their own initial outputs byte for byte. Default-versus-strict and math-only comparisons are diagnostic. The [separate comparator](../witness_detail/README.md) revisits each inventory with bounded memory and checks the original hashes and numerical bounds. A log entry precedes release of each measured inventory. Temporary tensors never leave the worker.

## CPU evidence

From the experiment directory run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for suite in witness_detail isolated_vjp stable_device stable_account
do
  python -B -m unittest discover -s "$suite/tests"
done
python -B -m stable_device.rehearse | sha256sum
```

Two independent two-rank Gloo rehearsals returned the original CPU report SHA-256 `860bb8750187316c8830a65e2134ea4a5acaaac60cee614d75254c057562c0e8`. All five scalar and tensor comparisons were exact. The DDP wrapper reported unused-parameter detection overhead. Keep that setting fixed across arms for this comparison. CPU equality is specific to this small case and software build.

## Authentication

[Entry checks](entry.py) bind the reader roster, launch manifest, source inventory, priority, time limit and required predecessor. The first predecessor must be the previously failed release. Before admitting a rate trial the operations reviewer must authenticate both terminal scheduler receipts against the corresponding independent invoice hashes, preserve the charges, and verify all five comparisons of the strict arithmetic run. The [timing study](../sustained_protocol/README.md) requires the same strict release and stops at a changed prefix. The [bundle reader](bundle.py) checks the chain of observations. It cannot query billing or give permission to spend.

Preserve the canonical output of `bundle.replay(directory, ticket, expected)` as an envelope with keys `summary` and `receipt`. Replay from private files twice. To project a verified raw report and check the public table use

```sh
python -BS -m stable_device.project "$PRIVATE_REPORT" --sha256 "$REPORT_PIN" >"$AGGREGATE"
python -BS -m stable_device.project "$AGGREGATE" --sha256 "$AGGREGATE_PIN" \
  --arithmetic "$NUMERICAL" --arithmetic-sha256 "$NUMERICAL_PIN"
```

Do not publish private reports or logs. The [summary table](../diagnostic_summary/README.md) accepts the independently authenticated envelopes of a matching pair. Any timing estimate describes this numerical policy at one width on generated data. It cannot establish a language-modeling improvement or qualify a student run.
