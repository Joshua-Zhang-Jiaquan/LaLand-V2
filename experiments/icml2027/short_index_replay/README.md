# Verify the compact index on the original development replays

[Design](DESIGN.md) · [Index](../short_index/DESIGN.md) · [524K parent](../backoff_state/README.md) · [4K parent](../backoff_shared/README.md)

The [4K comparison](4k.md) checked 2,680 queries on the 16 shared texts.
The [524K comparison](524k.md) checked 33,560 queries on the constructed
histories, including exchanged and cropped views. Both compact readers
reproduced their parent estimates. Two fresh CPU runs per panel produced
the same receipts. A 4K-only deployment would need much smaller arrays
than this fixed 524K implementation uses.

Run from experiments/icml2027 in the frozen CPU environment with NumPy
1.26.4 and g++ supporting C++17. Generated tests compile temporary libraries
and include reversed postings, forced collisions, future edits, scan
omission, private binding and synthetic score parity.

~~~bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s short_index_replay/tests -q
~~~

## Private reproduction

Use the paths from the linked parent protocols. Keep output stems outside
the checkout. Only aggregate receipts are printed. The 524K run requires
two independent short-reader reports, the original authenticated private
archive and the development bundle. The underlying exact gate, scores and
ordered recipients come from the pinned parent run.

~~~bash
set -euo pipefail
for pass in 1 2; do
  python -B -m short_index_replay.run \
    --pilot "$PILOT" --private "$PRIVATE" --first "$FIRST" --second "$SECOND" \
    --expected 6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0 \
    --receipt c63a07ffe0aa23d3329bb2d31abacacff4afd56c0876deb1e5c065f7d7afe8a0 \
    --source fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335 \
    --keyed 7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b \
    > "$OUTPUT.$pass.json"
done
cmp "$OUTPUT.1.json" "$OUTPUT.2.json"
sha256sum "$OUTPUT.1.json"
~~~

The separate 4K run uses the original historical validator, including its
CPU checks of archived FP32 means. No model path or training launcher is
used. Supply a different output stem.

~~~bash
set -euo pipefail
for pass in 1 2; do
  python -B -c 'from historical_reader import launch; import sys; launch(["-m","short_index_replay.shared",*sys.argv[1:]])' \
    --pilot "$PILOT" --primary "$PRIMARY" --base-dir "$BASE" \
    --archive "$ARCHIVE" --overlay "$OVERLAY" > "$COMMON.$pass.json"
done
cmp "$COMMON.1.json" "$COMMON.2.json"
sha256sum "$COMMON.1.json"
~~~

Each command compiles the normal compact implementation in a new temporary
directory. Keep the same compiler and environment for both passes. Changing
the toolchain can change the executable or library commitment.

## Public verification

Use a separately recorded receipt digest. Supply the second file when
available. Omit --repeat for a single public receipt.

~~~bash
python -BS -m short_index_replay.table "$RESULT" --sha256 "$PIN" --repeat "$SECOND_RECEIPT"
~~~

The verifier uses the standard library. It checks the parent commitment,
current program, canonical bytes, totals, votes by key length and static
payload arithmetic. A receipt commits to the build and earlier program.
Only a complete private replay rechecks the executable and actual postings.
A byte comparison alone cannot establish independent execution.

One query returns three lists. Each successful comparison checks the
positions, successor IDs, duplicate counts and order before scoring.
A crop filters by the start of the matching key. Both intact and exchanged
histories must also agree on this crop. All 256 accepted IDs advance both
indexes even when no short query is made. The 524K NumPy arrays use
20,961,208 bytes per stream, while the 4K prefill uses 153,528. The
compiled reader always reserves 8,388,608 array bytes, eight control
bytes and a reusable 108-byte result buffer. Python maps for suffix
updates, object overhead, allocation peaks, inputs, compilation, scan
scratch and concurrent reference copies are excluded. This is a static
layout comparison. It provides no serving or trainer speed estimate.
