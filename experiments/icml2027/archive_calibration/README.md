# Paired replay of the calibrated opening comparison

[Prospective comparison](DESIGN.md) · [Frozen rule](../calibrated_cache/__init__.py)
· [Previous intact policy](../backoff_state/TABLES.md)

This is an offline development analysis. It never calls a model. The
authenticated parent supplies the accepted histories, ordered exact
postings and per-target 4K neural losses including the trained pointer.
The replay requires byte equality with the previous adaptive aggregate
and retains its intact trajectory. It rechecks the exact rows by direct
prefix scans, including boundary clipping, then builds the short lists
under **each view’s own gate**. If a cropped exact hit disappears, the
local fallback must run. The original short-only controls would have
left that fallback closed.

## Commands

Use the original NumPy 1.26.4 environment from experiments/icml2027.
The tests use tiny generated prefixes and invented losses only.

~~~bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s archive_calibration/tests -v
~~~

For authorized replay use only the same absolute paths as the
[previous archive](../backoff_state/README.md). PILOT identifies the
development bundle, PRIVATE the short-reader score archive and FIRST
and SECOND its separate byte-identical public captures. Use a fresh
output path outside the repository. Only an aggregate goes to stdout.

~~~bash
nice -n 12 python -B -m archive_calibration.run \
  --pilot "$PILOT" --private "$PRIVATE" --first "$FIRST" --second "$SECOND" \
  --expected 6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0 \
  --receipt c63a07ffe0aa23d3329bb2d31abacacff4afd56c0876deb1e5c065f7d7afe8a0 \
  --source fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335 \
  --keyed 7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b \
  > "$RESULT"
~~~

The public verifier uses only the standard library. Supply an independently
witnessed result digest. It checks commitments, aggregate identities,
band arithmetic, support, signs and decisions. Regenerating the draws
and checking the underlying scans require the authenticated replay.

~~~bash
python -BS -m archive_calibration.table "$RESULT" --sha256 "$PIN"
~~~

## Cost and scope

Each calibrated view uses eight log weights. It needs one four-ID
query per target and three shorter queries on a miss, each returning
at most four postings. Across the three views that is 30,720 logical
four-ID lookups. The report counts shorter lookups and returned votes.
The 256 accepted IDs update the underlying lists even on closed gates.

The audit also reruns the parent. Its two full indexes per history
supply exact rows for intact and exchange. The recent crop is checked
from both, preserving absolute positions. The additional 120 short
indexes built in sequence cover 52,561,920 prefill positions, with
three sorted arrays of keys and positions per build. The parent alone
retains 80 MiB of uint32 IDs plus its Python index and intermediates.
The audit adds direct prefix scans and high-precision probability
products. No memory or speed outcome follows from these logical counts.

Comparing intact policies changes how the local posterior, source credit
and copy fraction enter the forecast. Only the two calibrated history
contrasts keep the prediction rule fixed. The support split refers to
direct votes in the calibrated histogram. On unsupported targets a
relative improvement can reflect a smaller penalty for an incorrect
copy. It cannot imply that calibration raised the native probability
there. The 20-pair comparison reuses one seed and packed development
histories. No wider context is provided to neural attention.
