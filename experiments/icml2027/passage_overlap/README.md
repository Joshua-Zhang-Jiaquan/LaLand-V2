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
