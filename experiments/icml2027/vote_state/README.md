# Reweight distant votes using previous predictions

[Fixed design and decisions](DESIGN.md) · [Prior abstention result](../remote_abstain/README.md) · [Online update](filter.py) · [Independent products](reference.py)

The calibrated copy reader decides whether to use the current posting list. A second state controls how much probability that list can place on occurrences in an older part of the sequence. Returning a remote share gives it to the native model while retaining each local share. If both occurrences support the same word, only the remote contribution changes.

The candidate called `safe` mixes a gate-specific posterior, a switching posterior and a constant half weight. The name refers to its cumulative log-loss bound. Individual predictions can be worse. The [test](DESIGN.md#decisions) also compares it with keeping, returning, a single global posterior, a shorter lookup and a partner's opening. Each panel uses all 256 scored predictions from each development history.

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
