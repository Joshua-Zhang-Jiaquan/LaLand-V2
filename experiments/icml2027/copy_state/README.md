# Tracking copy reliability within a decoding block

The [training replay](evidence/training-2048.json) supports a small causal correction to the copy head on previously seen training text. The next question is whether the correction transfers to the [frozen development comparison](DEVELOPMENT.md) without another fit. This replay cannot establish a longer usable context.

## Four coefficients and one scalar

F2 already predicts a probability `g` of using its pointer. Given an observed token, `q` is the original pointer branch's posterior share of the probability assigned to that token, summing probability across repeated addresses. The difference `q − g` is the derivative of the original log probability with respect to the gate logit.

- Before the first prediction of each 32-token block set the state to zero.
- For each prediction add `w0 + w1 (2g − 1) + w2 first + w3 state` to the original gate logit. Here `first` is 1 at the first slot and 0 elsewhere.
- Only after scoring the token, replace the state with `(7 state + q − g) / 8`. Compute both inputs from the original head on the realized prefix.

The fitted weights for this checkpoint are approximately −0.23143, −0.45164, 0.10133 and 2.87547. Use the full precision coefficients in the replay. [The specification](DESIGN.md) gives the training objective, and [the controls](ROBUSTNESS.md) vary only the fourth input. The predictor changes the mixture of two existing distributions. It cannot add a missing address, change which pages were selected, or carry a reliability estimate across block boundaries.

## Replaying the early training packets

F2 was frozen at update 2,048 with seed 42. Use 256 plain training documents to fit and 128 from a different training packet to measure transfer. Each contributes its last 256 targets. All had already been available during model training. Positive differences favor the recurrent correction D. Intervals use 10,000 paired draws of whole documents.

| Reference minus D, nats per target | 16K mean [95% interval] | 4K mean |
|---|---:|---:|
| C, static calibration | 0.004588 [0.003201, 0.006047] | 0.004970 |
| A, original head | 0.004799 [0.003014, 0.006742] | 0.004924 |
| D with state fixed to zero | 0.005447 [0.003939, 0.007046] | 0.005784 |
| Previous residual only | 0.002065 [0.001032, 0.003169] | 0.002292 |
| Previous gate average | 0.004438 [0.003097, 0.005873] | 0.004825 |
| Position within block | 0.004585 [0.003200, 0.006046] | 0.004966 |

D improved more over C at 4K. Its incremental benefit at 16K minus 4K was −0.000382 [−0.000648, −0.000128] nats. This supports short-term calibration as the leading explanation. The [dense replay](evidence/training-2048.dense.json) agreed within 3×10⁻¹⁵ nats on its independent full-vocabulary checks. Maximum disagreement with the original FP32 implementation was 0.000191 nats, close to the predefined 0.0002 cutoff. See the [numerical checks](VERIFICATION.md) for scope.

## Reproduction

Use a CPU environment with the repository root, `experiments/icml2027` and `experiments/hl-block200` on `PYTHONPATH`. Set `ROOT` to the private cycle-four root, `PILOT` to the existing pilot root and `PRIVATE` to a fresh private directory outside the repository. Run from `experiments/icml2027`. Use the last printed receipt to resume after an interruption. Keep all row files private.

```sh
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider copy_state/tests
python -B -m copy_state --pilot "$PILOT" --root "$ROOT" --private "$PRIVATE" > training.json
cmp training.json copy_state/evidence/training-2048.json
receipt=$(python -BS -c 'import json; print(json.load(open("training.json"))["receipt"])')
expected=$(sha256sum training.json | cut -d' ' -f1)
python -B -m copy_state.dense --pilot "$PILOT" --root "$ROOT" --private "$PRIVATE" \
    --receipt "$receipt" --report training.json --expected "$expected" > dense.json
cmp dense.json copy_state/evidence/training-2048.dense.json
python -B -m copy_state.development --pilot "$PILOT" --root "$ROOT" \
    --private "$PRIVATE.dev" > development.json
```

See the [frozen transfer](TRANSFER.md) for the development result and the [later checkpoint protocol](../copy_late/DESIGN.md) for the next comparison.
