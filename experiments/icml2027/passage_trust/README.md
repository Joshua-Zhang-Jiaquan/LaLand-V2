# Let accepted words determine when to stop reading earlier passages

[Design and decisions](DESIGN.md) · [Original measurements](../passage_read/README.md) · [Prediction rule](mix.py) · [Independent check](evidence.py)

The [previous read](../passage_read/ordinary.md) helped words outside
the existing sparse predictions on ordinary histories. It cost loss on
words with a sparse increment. On the [packed histories](../passage_read/packed.md)
both groups lost. This test keeps each sparse increment intact. It uses
some of the probability mass assigned to the neural model to introduce
words from earlier passages.

A second change limits how much continued retrieval can cost. Before
each query, check whether a complete miss could take cumulative extra
loss above log(2) nats relative to the unchanged adaptive reader. If so,
use that reader alone for the rest of this suffix. This comparison
requires only the four weights available from previously accepted
words. A lookup has no access to the target being predicted.

The probability of the observed words under the unchanged reader divided
by their probability under the mixture can never exceed two. The
guarantee applies to each 256-token prediction suffix and its prefixes.
It cannot establish that the mixture helps. The opening index and the
original adaptive model still carry their full cost.

## Stopping saved reads but failed the quality checks

[16K paired results](ordinary.md) · [524K paired results](packed.md) · [16K aggregate](ordinary.json) · [524K aggregate](packed.json)

Keep passage retrieval off by default. The stopping rule skipped about
two in five queries on the ordinary histories and five in eight on the
packed histories. Both panels met the 25% work reduction target. Neither met all
three quality checks, so the design calls for no timing trial.

| Reused panel | Pairs | Adaptive NLL | Guard NLL | Gain in nats per target | Joint 97.5% interval | Pairs improved | Lookups |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary 16K | 120 | 3.260517 | 3.251325 | +0.009191 | [+0.004572, +0.013811] | 66 | 37,243 / 61,440 |
| Packed 524K | 20 | 4.064642 | 4.067014 | −0.002372 | [−0.002950, −0.001795] | 1 | 3,834 / 10,240 |

Each gain subtracts the guard's loss from that of the unchanged
adaptive forecast. F2 stayed at step 11,778 with a 4K neural window.
Both directions of each opening exchange stayed together in all
12 comparisons per panel. Two independent processes reproduced the
same aggregate and table bytes for each panel.

**Ordinary histories.** The guard lowered loss against the adaptive
forecast. It lost 0.001684 nats to the previous reader. The interval
allows a loss of 0.003000, beyond the 0.002 tolerance. Its gain over
rotated passage values was 0.002919 [−0.000042, +0.005879], leaving
the importance of value alignment unresolved. Both crop and exchange
comparisons passed. The improvement still came from words without a
sparse increment. Those words contributed +0.012361 nats against
−0.003169 from words with an increment.

**Packed histories.** The guard recovered 0.000922 nats relative to
the previous read, yet the unchanged adaptive forecast won on 19 of
20 pairs. Both groups of words lost. Gains over crop and exchange
became negative after trimming. These histories give no evidence of
useful retrieval beyond position 262,144.

**Cost and controls.** The guard stopped early on 140 of 240 ordinary
suffixes and 36 of 40 packed suffixes. The observed maximum cumulative
extra loss stayed below log(2) on both panels. A protected reader with
half its prior mass on the unchanged forecast and no early stop beat
the guard on both. It incurred more lookups and remains a diagnostic.
The lookup counts include misses on the guard path. They do not
estimate end-to-end latency, energy or memory savings.

## Reproduction

From `experiments/icml2027`, use the original CPU environment and run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m pytest --import-mode=importlib -p no:cacheprovider -q \
  passage_trust/tests passage_read/tests vote_state/tests
```

Tests use generated histories and public control summaries. They check
the accepted prefix, an empty lookup, overlapping terms, the 41-query
cutoff under complete misses, numeric extremes and both paired layouts.

For a full development replay use the authenticated inputs and CPU
interpreter from [the previous study](../passage_read/README.md).
Keep the two existing sets of arguments and use `passage_trust.run`
as the module. Each run reproduces and verifies all bytes of its earlier
aggregate, then reports the new paired differences. Run each panel
twice in fresh processes. Use `python -B -m passage_trust.verify FILE`
on the aggregate to verify and produce its tables. A comparison of
logical lookup counts does not measure inference latency.
