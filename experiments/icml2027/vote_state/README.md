# Reweight distant votes using previous predictions

[Fixed design and decisions](DESIGN.md) · [Prior abstention result](../remote_abstain/README.md) · [Online update](filter.py) · [Independent products](reference.py)

The calibrated copy reader decides whether to use the current posting list. A second state controls how much probability that list can place on occurrences in an older part of the sequence. Returning a remote share gives it to the native model while retaining each local share. If both occurrences support the same word, only the remote contribution changes.

The candidate called `safe` mixes a gate-specific posterior, a switching posterior and a constant half weight. The name refers to its cumulative log-loss bound. Individual predictions can be worse. The [test](DESIGN.md#decisions) also compares it with keeping, returning, a single global posterior, a shorter lookup and a partner's opening. Each panel uses all 256 scored predictions from each development history.

## Where adapting distant votes helped

**The online rule passed both tests on ordinary 16K histories. Neither test passed on packed 524K histories.** Keep the rule as a 16K development candidate. This experiment does not establish consistent benefits across lengths.

[Ordinary tables](ordinary.md) · [Packed tables](packed.md) · [16K aggregate](ordinary.json) · [524K aggregate](packed.json)

| Measured on the final 256 predictions | Ordinary 16K | Packed 524K |
|---|---:|---:|
| Histories / reciprocal pairs | 240 / 120 | 40 / 20 |
| Predictions | 61,440 | 10,240 |
| Always keep the distant share, NLL | 3.266350 | 4.067260 |
| Online mixture, NLL | **3.260517** | **4.064642** |
| Gain over keeping | +0.005833 [0.003697, 0.007968] | +0.002618 [0.000331, 0.004905] |
| Gain over returning | +0.085037 [0.038156, 0.131918] | +0.109221 [−0.189995, 0.408436] |
| Gain over fixed half | +0.007044 [0.001366, 0.012722] | +0.012675 [−0.023111, 0.048461] |
| Gain over pooling | +0.003277 [0.001835, 0.004720] | −0.000145 [−0.001084, 0.000793] |
| Gain over recent lookup | +0.063676 [0.022124, 0.105228] | +0.104887 [−0.188439, 0.398213] |
| Gain over an exchanged opening | +0.063365 [0.021856, 0.104875] | +0.090224 [−0.206439, 0.386888] |

Positive differences favor the online mixture, named `safe` in the implementation. Intervals use 10,000 paired resamples within domains. Each panel uses a 97.5% simultaneous band across ten contrasts, allocating the error rate across two panels. Development decisions use unrounded values.

* **16K.** The rule improved on keeping the distant vote in 90 of 120 reciprocal pairs and lowered average loss in all four domains. It exceeded 0.002 nats against keeping and cleared the four required comparisons. The 0.000603 difference to the switching-only variant remained uncertain. The additional-history test also passed against both the recent view and exchanged opening.
* **524K.** The rule beat always keeping on 16 of 20 pairs. It also helped after exchanging openings. This is consistent with suppressing misleading votes. The pooled rule had slightly lower mean loss and the comparison was inconclusive. Exchanging the opening while adapting both views favored the intact opening in only ten pairs. Removing the three largest positive pair differences changed this last gain from +0.090224 to −0.016492. That sensitivity check is descriptive. It cannot rescue or overturn the registered test.

The endpoints differ in more than length. Ordinary histories span four domains and hold out the opening 12,288 positions from the recent comparator. Packed histories cover English and Chinese, with an opening of 258,048 positions and a retained history of 266,240. All views use a **4K neural window**. A packed lookup result cannot establish comprehension of a continuous 524K document. The earlier [short-match abstention experiment](../remote_abstain/README.md) returned distant shares only on short matches. The present study covers exact and short matches.

Each panel replayed twice to identical bytes. All inherited checks and independent high-precision prefix bounds passed. The rule adds eleven FP64 values, 88 bytes of numeric state, on top of the calibrated reader. This calculation excludes the existing index and runtime overhead. The test measures external state updates on accepted text, with no new model training, transfer or serving-time claim.

## What it costs

The additional filter uses the original ordered postings, at most 12 sparse words and the same native distribution. It needs neither a second neural call nor an extra index. The three-component candidate uses two pairs of weights per gate, plus three component weights. Storing 11 FP64 log weights takes 88 bytes of payload. The implementation also maintains two log weights for the pooled control, for 104 bytes total plus the step counter. The underlying calibrated reader, token index, interpreter objects and temporary distributions are separate. The audit also constructs the earlier rotation control and verifies the laws by independent products. These figures are logical storage counts. They do not measure process memory or time.

## Streaming API

The caller supplies the two calibrated distributions from the same closed prefix. Only the accepted token and native loss enter the observation. The calibrated reader updates on the unchanged K prediction alongside this filter.

```python
from vote_state.filter import State

trust = State()
for step in range(256):
    keep, returned, gate, eligible = endpoints(step)
    prediction = trust.predict(keep, returned, gate, eligible)
    accepted, native_loss = accept(prediction.laws["safe"])
    losses, trust = prediction.observe(accepted, native_loss)
    commit_to_original_reader(accepted, native_loss)
```

Here `endpoints`, `accept` and `commit_to_original_reader` denote application callbacks. See [the replay adapter](observe.py) for the complete order of operations.

## Reproduction

Run from `experiments/icml2027`. Generated tests include both hooks, synthetic 256-step distributions, inactive gates, conflicting votes, agreement with high-precision products, paired resampling, corrupt aggregates and rejection of incomplete inputs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s vote_state/tests -v
```

For authorized CPU replay, use the original NumPy 1.26.4 environment. Use the absolute inputs and original receipts specified by the [ordinary calibration](../calibrated_cache/README.md) and [packed vote intervention](../remote_abstain/README.md). Keep the two argument sets distinct. Both output paths must be fresh files outside the repository. The historical ordinary validator requires its own original dependencies.

```bash
python -B -c 'from historical_reader import launch; import sys; launch(["-m","vote_state.run",*sys.argv[1:]])' \
  ordinary --pilot "$PILOT" --root "$ROOT" --private "$ORDINARY" --receipt "$ORDINARY_RECEIPT" \
  --endpoint "$ENDPOINT" --shared "$SHARED" --primary "$PRIMARY" --base "$BASE" \
  > "$ORDINARY_RESULT"

python -B -m vote_state.run packed --pilot "$PILOT" --private "$PACKED" \
  --first "$FIRST" --second "$SECOND" --expected "$EXPECTED" --receipt "$PACKED_RECEIPT" \
  --source "$SOURCE" --keyed "$KEYED" > "$PACKED_RESULT"
```

Only aggregate results go to standard output after the parent replays and registered numerical checks succeed. Keep logs private. Run each panel twice and compare bytes. To verify one published result with the standard library and a separately witnessed SHA-256, run

```bash
python -BS -m vote_state.report "$RESULT" --sha256 "$PIN"
```

The renderer checks the identities of the study, reference means, domain weights, contrast arithmetic, gate counts, prefix limits, intervals and decisions. Recomputing individual likelihoods or resampling private pairs requires an authorized replay.
