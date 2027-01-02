# Online trust by position in the opening

[Design and thresholds](DESIGN.md) · [Update](state.py) · [Independent products](reference.py) · [Earlier global rule](../vote_state/README.md)

When a matching phrase points to a continuation early in the history,
how much of its assigned probability should the reader keep? The new
rule learns one retention probability per 4,096 earlier positions.
An interleaved control has the same number of persistent scalars. The
comparison holds the neural model, proposed continuations and
per-occurrence assignments fixed.

## Decision on regional memory

[Ordinary estimates](ordinary.md) · [Packed estimates](packed.md) · [Ordinary aggregate](ordinary.json) · [Packed aggregate](packed.json)

**Keep the earlier adaptive rule as the ordinary reference.** The
location criterion failed on both panels. On ordinary inputs, updating
a separate probability for each region improved on pooling, but only
by 0.001759 nats against the required 0.002. The earlier adaptive rule
still had lower loss by 0.001519 nats. With packed inputs the
region gain over pooling was 0.000105 [−0.001351, +0.001560].

The distance test passed on the ordinary histories. The intact
opening helped against both cropping and exchanging the opening.
Both gains remained above 0.042 nats after removing the three
most favorable pairs separately for each comparison. Every ordinary
domain had a positive untrimmed mean in both comparisons.

![Loss gains and sensitivity of intact openings](distance.svg)

| Sequence | Comparator | Mean gain | Simultaneous 97.5% interval | Favorable pairs | Trimmed mean |
|---|---|---:|---:|---:|---:|
| Ordinary 16K | Recent 4,096 | +0.062157 | [+0.019857, +0.104457] | 103/120 | +0.042154 |
| Ordinary 16K | Exchanged opening | +0.062033 | [+0.019772, +0.104294] | 100/120 | +0.042058 |
| Packed 524K | Recent 266,240 | +0.105137 | [−0.177670, +0.387944] | 13/20 | −0.000834 |
| Packed 524K | Exchanged opening | +0.090928 | [−0.195115, +0.376970] | 10/20 | −0.016247 |

### What the long comparison tells us

In the packed comparison both intervals include zero and both
trimmed gains are negative. Exchanging the opening increased loss
by 0.202414 nats in English and decreased it by 0.020559 in Chinese.
Thus the data leave the value of retaining evidence beyond 262,144
tokens unresolved. There are only 20 reciprocal pairs on this
panel. A larger mean than the ordinary result does not establish
that the method benefits more from longer contexts.

Each view uses the same F2 step 11,778 predictions from a 4K neural
window. The older material is available to a separate lookup. The
minimum lag of a distant successor is 3,841 on ordinary inputs and
265,985 on packed inputs. The latter histories concatenate texts.
The location state adds three or 63 log odds respectively, before
any bookkeeping, with the same number for the interleaved control.
No new neural pass or independent test was performed.

### Replication

Two complete CPU runs per panel reproduced the earlier calibration
and pooled trajectories and generated identical result and table
bytes. The largest absolute discrepancy with the independent
prediction check was below 4 × 10⁻¹⁵. Independent bootstrap
calculations differed by at most 3.34 × 10⁻¹⁶. To reproduce the
displayed tables and plot from these aggregate files, run the
following from `experiments/icml2027`.

```sh
python -B -m region_trust.verify region_trust/ordinary.json | cmp - region_trust/ordinary.md
python -B -m region_trust.verify region_trust/packed.json | cmp - region_trust/packed.md
python -B -m region_trust.figure | cmp - region_trust/distance.svg
```

## Verification

From `experiments/icml2027` in the original CPU environment, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest --import-mode=importlib -p no:cacheprovider -q \
  region_trust/tests vote_state/tests remote_abstain/tests
```

The generated checks cover multi-group updates, assignment to
overlapping words, the earlier global posterior, independently
recomputed probabilities and both stratified resampling layouts.
They contain no language-model benchmarks.

In the authorized development environment, use the same arguments,
CPU interpreter and receipt checks as the
[earlier runner](../vote_state/README.md), replacing only the Python
module `vote_state.run` with `region_trust.run`. Reproduce each panel
twice in a fresh process. The command emits an aggregate on standard
output only after verifying the earlier panel. Run
`python -B -m region_trust.verify FILE` on the emitted JSON to check
the source pins, totals, retained measurements and decision boundaries
and regenerate a table. Individual scores require the private inputs.
