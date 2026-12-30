# Within-checkpoint test of S21's tied state cell

[Design](DESIGN.md) · [Frozen screen endpoint](../../../results/icml2027/screens/s21-local-s42.json) · [Earlier training contrasts](../../../results/icml2027/screens/STATE.md)

The [view](view.py) calls the existing prepare function on a private object. An observer keeps the input to each of two tied cells. The original forward supplies the trained decoder plan. Two additional output projections of the observed states and a bypass yield the other three plans. No hooks or model changes persist. All four conditions share one bank, one selected pair and the same trained copy head. Only the trained local case is eligible for this code path.

The [scorer](scoring.py) uses all 32 causal slots per block for ordinary text. For linked and single questions it completes four separate greedy reveals for each condition before scoring the teacher-forced target. The reveal seed is matched. Native comparisons re-run the unmodified path for the initial text pair in each domain and length, the first linked question in each language and both versions of the first single-key trial in each language. These additional checks are outside the measured arms. Runtime here cannot estimate serving latency.

## Verification before measurement

The training recipe, complete step-512 checkpoint SHA-256, sidecar, public release, tokenizer and panel identifiers were checked against the registered sources. The two numerical modules were implemented separately. All 27 synthetic CPU checks passed, including native comparisons in FP32 and BF16, changed future tokens, malformed manifests and disallowed restarts. The independent analysis on invented data checked all 310 language and 432 generation estimates and intervals. No trained-model outcome is asserted by these checks.

## Reproduce the private packets

Set `DATA` to the established development data root, `CHECKPOINT` to the approved S21 weights and `PRIVATE` to an existing, absolute, owner-only directory outside the repository and inputs. Run from the repository root. These CPU source identities include the software versions. Check identity separately against this table. A mismatch requires investigation before any run.

| Packet | Expected SHA-256 |
|---|---|
| generation | `b9d1e8d3897a77cfa7d088886b3d2c3967b54dc98730a6b5f73c8c01eb1affcc` |
| 4096 | `6059421d690eb071b846d3868dc7172192dd1d056d989fbcffd6712cf5121f2e` |
| 16384 | `c168be964eee8d7b06a9ddb45d9d7f96d73613745e8a543edf02d648513fb4ab` |

```bash
umask 077
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest --import-mode=importlib -q experiments/icml2027/loop_effect/tests
python -m loop_effect.worker identity generation 4096 16384
python -u -m loop_effect.worker run "$PART" --data "$DATA" --checkpoint "$CHECKPOINT" \
    --expected "$SOURCE" --out "$PRIVATE/$PART"
```

Use one fresh directory and matching `PART` and `SOURCE` per row. Each sealed unit contains a full set of same-prefix plans and predictions. A language unit is a pair of ordinary documents. A generation unit is an entire linked document or a single-key trial with both layouts. For a restart supply `--resume "$PROGRESS"` from the independently recorded most recent `sealed unit` line. A changed prefix or out-of-order item blocks replay. Record the final `complete` hashes outside the packet and keep all row data private.

## Review in new processes

Use the paired packet order below. The review reads the original development source identities but does not load a neural model. Supply the registered source digests and the actual logged completion digests independently. Run the review twice with separate unused output names. Compare both files before publication. Use the logged aggregate SHA-256 from the review in the separate [direct resampling program](reproduce.py).

```bash
python -m loop_effect.worker review generation --data "$DATA" \
    --packets "$PRIVATE/generation" --complete "$G" --expected "$G_SOURCE" \
    --out "$PRIVATE/answers.json"
python -m loop_effect.reproduce --aggregate "$PRIVATE/answers.json" --digest "$G_REVIEW" \
    --packets "$PRIVATE/generation" --complete "$G"
python -m loop_effect.worker review 4096 16384 --data "$DATA" \
    --packets "$PRIVATE/4096" "$PRIVATE/16384" --complete "$S" "$L" \
    --expected "$S_SOURCE" "$L_SOURCE" --out "$PRIVATE/language.json"
python -m loop_effect.reproduce --aggregate "$PRIVATE/language.json" --digest "$T_REVIEW" \
    --packets "$PRIVATE/4096" "$PRIVATE/16384" --complete "$S" "$L"
```

The two review runs measure repeatability of the calculation over the same scores. Direct resampling checks the implementation independently. All intervals concern one checkpoint and reused development documents.

### Generation evidence

[The reported answer comparison](../../../results/icml2027/screens/S21-LOOP.md) includes a separate transition check because equal margins can hide offsetting gains and losses. After both reviews above agree, run `python -m loop_results.generation` for the public consistency check. With the original private packet, run `python -m loop_results.generation --packet "$PRIVATE/generation"` and compare the printed aggregate with [the published transitions](../../../results/icml2027/screens/s21-loop-transitions.json).

### Text evidence

Run the text review twice in clean processes to separate absolute paths and retain the review digest as `T_REVIEW`. Reproduce the underlying intervals from the sealed packets as above. The [release check](../loop_results/text.py) compares both review files byte for byte, checks the registered workers and validates the 310 estimates, group sizes, contrasts and interval structure. It accepts only the summary fields. Review the output privately before publication.

```sh
python -m loop_results.text --pair "$PRIVATE/language.json" "$PRIVATE/repeat.json" \
    --sha256 "$T_REVIEW" > "$PRIVATE/checked-text.json"
```

Once an aggregate is public, `python -m loop_results.text --sha256 "$T_REVIEW"` checks its integrity and reports the direction of the primary contrast. The public aggregate alone cannot reproduce the underlying document resampling.
