# Measuring strict decoder and vocabulary costs

[Registration](DESIGN.md) · [Decoder](../decoder_unit/README.md) · [Vocabulary](../vocab_unit/README.md) · [Decision rule](../unit_summary/README.md)

[Measurements](../unit_summary/TABLES.md) · [Cost](../unit_account/TABLES.md)

All eight devices returned complete records under the strict arithmetic
policy. Two replays of the private records agreed on the [aggregate](../unit_summary/result.json).
The pinned build came from [b091516](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/b0915164e9f07bf4f9c398c9af7530c393b5552a26224496c8267f1c5e111fd4).
The verified bundle digest was `7554742caa9e7a1418ba8d3b6ee1c388fb8b8aa614dd03f7e1da93118c811e69`.

This package contains the worker and the independent receipt replay. It
has no scheduler client. A component timing never qualifies a 10B run.
The decoder branch uses static addresses to test graph replay. The
vocabulary branch tries to avoid dense scratch allocations in the loss
derivative. Only the latter processes vocabulary rows. Decoder timings
exclude the head and head timings exclude the decoder, teacher, lookup
and communication. Do not add the isolated rates or apply the faster
ratio to a full training update.

## Verification

Run in `experiments/icml2027` with one CPU thread and Python 3.11. Use a
checkout that includes the sibling packages. No accelerator is required
for the receipt tests.

```bash
for d in unit_device unit_summary
do
  python -BS -m unittest discover -s "$d/tests"
done
for d in decoder_unit vocab_unit
do
  python -B -m unittest discover -s "$d/tests"
done
```

An operator must materialize an authenticated committed tree and bind a
single reviewed attempt after all preceding invoices have settled.
The [isolated entry point](entry.py) requires `python -IBS`, a canonical
private worker directory, the original pilot root and an independent
manifest digest. It accepts no model, data, project or width override.
The launcher checks the [strict timing](../stable_device/README.md)
bundle and the four original closure commitments. Only after validation
does it start the [ranks](rank.py). Each writes a private aggregate under
a distinct filename. The launcher assembles one report after every rank
has exited. Physical identities are salted with the manifest and never
published. The evidence relies on authentic observations by those workers.

To replay a successful attempt with its two private folders and independently
retained pins, run the following in the matching source checkout.

```bash
python -BS - "$WORK" "$TIMING" "$TICKET" "$RECEIPT" <<'PY' > "$OUT"
from pathlib import Path
import sys
from unit_device.bundle import replay
from unit_device.entry import canonical
w, t, ticket, receipt = sys.argv[1:]
public, checked = replay(Path(w), Path(t), ticket, receipt)
assert checked == receipt
print(canonical(public).decode())
PY
python -BS -m unit_summary "$OUT" --sha256 "$PUBLIC_PIN"
```

The public digest binds the output bytes including the final newline.
The measurement receipt above also binds private evidence and differs
from the scheduler receipt. Verify the invoice separately. Failed runs
remain billable even when no numerical summary can be authenticated.
