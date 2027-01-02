# Immediate contribution of distant successor values

[Registered design](DESIGN.md) · [Known limit of the recent-only control](LIMIT.md) · [Original calibrated opening study](../archive_calibration/TABLES.md)

This offline development diagnostic changes the word returned at a posting in the oldest 258,048 positions of a 524,288-position history. It preserves the lookup, lag, winner ties, 4K neural likelihood and pre-observation calibration weights. Changing a value on the short gate can also change the number of distinct words in a list. The report gives this sensitivity separately. The exact, short and combined rotations are one-step interventions. Only the intact state advances. Recent comes from the independently updated calibrated control.

## Generated validation

Run from `experiments/icml2027` with the original NumPy 1.26.4 environment. The tests construct artificial tokens, postings, losses and pair effects. They require no development inputs or model.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s remote_value/tests -v
```

## Authorized replay only

The [runner](run.py) takes the [parent command's arguments](../archive_calibration/README.md) unchanged. Use its independently authenticated absolute paths for the development bundle, private score archive and two separate previous captures. Choose a fresh output path outside version control. The runner binds private function copies to observe each verified list without changing the original modules. Its only standard output is a case-free JSON aggregate after the earlier calibrated aggregate reproduces byte for byte. It loads no checkpoint and runs no neural inference.

```bash
nice -n 15 python -B -m remote_value.run \
  --pilot "$PILOT" --private "$PRIVATE" --first "$FIRST" --second "$SECOND" \
  --expected 6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0 \
  --receipt c63a07ffe0aa23d3329bb2d31abacacff4afd56c0876deb1e5c065f7d7afe8a0 \
  --source fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335 \
  --keyed 7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b \
  > "$RESULT"
```

The observer shares the parent's verified inputs for each document. Its retained traces contain per-target losses, support flags and counters in memory. No additional dense index is built. The parent itself retains 80 MiB of raw document buffers plus runtime, lookup and validation storage. The generated test footprint cannot bound that full replay.

## Public verification

Use a separately witnessed SHA-256 of the new result. The [public verifier](table.py) uses the standard library and verifies the authenticated parent, source identities, schema, arithmetic, gate additivity, support, feasible counts, paired signs and decisions. It cannot independently regenerate per-position outputs or resample the raw pair effects. Those require the authorized replay.

```bash
python -BS -m remote_value.table "$RESULT" --sha256 "$PIN"
```

Only positive simultaneous lower limits for both the combined rotation penalty and the recent comparison support the joint development statement. The rotated intervention may introduce misleading evidence. It cannot establish native neural memory or address quality of the separate compact-key reader.
