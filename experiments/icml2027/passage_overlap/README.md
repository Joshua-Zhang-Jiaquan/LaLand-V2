# Is selection better than word counts?

[Protocol](DESIGN.md) · [Scoring](score.py) · [Controls and statistics](report.py) · [Original readers](../crossed_history/PRIMARY.md)

The [earlier passage results](../passage_read/ordinary.md) leave open
whether a few retrieved passages predict more than generic word
frequencies. This comparison keeps the neural window, lookup history,
target positions and fitted readers fixed. Each earlier histogram
changes only the final probability distribution.

The primary base is RL. It has contextual keys in the short window
and lexical information over all 16K positions. C4_16 is a simpler
copy forecast. RA also uses stored neural keys from the opening.
All three score the same shifted 64 histories. The earlier 240-history
study uses different target positions.

## Selection did not improve the primary contextual reader

[Seventeen paired differences](TABLES.md) · [Verified aggregate](result.json)

The gain from adding four passages was smaller on RL than on calibrated
copy by 0.011161 nats per token, with a simultaneous 95% interval of
[0.003180, 0.019143]. Both compared the same final 256 tokens on 64
histories. The incremental change between RL and RA remained unresolved.

| Frozen reader | Base NLL | With selection | Gain | Joint 95% interval | Histories improved |
|---|---:|---:|---:|---:|---:|
| Calibrated copy (C4_16) | 3.034984 | 3.025006 | +0.009978 | [−0.000070, +0.020026] | 25/64 |
| Local contextual (RL) | 2.778280 | 2.779464 | −0.001183 | [−0.005373, +0.003006] | 6/64 |
| Aligned archive (RA) | 2.637665 | 2.641179 | −0.003513 | [−0.004654, −0.002372] | 4/64 |

No reader passed the selection criteria. Counts over the entire
opening gave a lower mean loss than selecting passages on all three,
but all three differences were unresolved. On RL, distant returns
contributed +0.003078 nats and local returns −0.003514. The occurrence
groups depend on the observed target. Using them to choose an arm
before prediction would leak the answer.

On RA, stopping avoided 73.16% of logical lookups and recovered
0.001291 nats versus always selecting. Its loss of 2.639888 remained
above the original 2.637665. Keep both add-ons off. The ordinary
passage result on the other panel does not justify using the same
technique with a stronger contextual forecast.

Both complete replays produced identical records. Seven edits checked
479 prefix positions, and independent scoring checked all conditional
losses and stopping decisions. This study uses development data only.

## Reproduction

Use the original CPU environment from `experiments/icml2027`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest --import-mode=importlib -p no:cacheprovider -q passage_overlap/tests
```

The tests use generated histories and published control summaries.
A full replay requires the original ordinary 4 × 59 × 16,384 int32
inventory and the earlier crossed score archive. The archive contains
the original binding, all 71 receipts and the 64 unmodified score
packs. Authentication includes the seven earlier edit receipts.
The program reads only the selected development forecasts. It needs
no checkpoint or decoder execution. In that environment use

```sh
python -B -m passage_overlap.run --inventory "$INPUTS" --archive "$SCORES" > run1.json
python -B -m passage_overlap.run --inventory "$INPUTS" --archive "$SCORES" > run2.json
cmp run1.json run2.json
python -B -m passage_overlap.verify run1.json
```

Only the aggregate is emitted. The indicator of a stopped read is
evaluated before retrieval and charged separately. The offline scorer
shares the proposed words across the full and stopped controls, so
logical savings cannot be interpreted as lower measured latency.
