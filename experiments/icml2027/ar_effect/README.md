# S30 state depth at inference

[Registered design](DESIGN.md) · [S29](../../../results/icml2027/screens/s29-flat-ar-s42.json) · [S30](../../../results/icml2027/screens/s30-flat-ar-loop-s42.json) · [Earlier masked comparison](../loop_effect/README.md)

This experiment asks whether the model with the lowest 16K language loss among the verified screens benefits from its second tied update at inference. The [plan view](view.py) observes the original trajectory with a flat, autoregressive guard. The [scorer](scoring.py) uses the trained pointer at every depth, causal shifting inside the decoder and time one for every AR prediction. Each ordinary batch shares one prefix within S30. For answers, generation uses no correct answer ID. Loss scoring then exposes the preceding correct IDs. Neither path updates parameters.

We reuse the S21 packet, statistics and independent resampling code with private function bindings. Bindings affect no other process or model. The [worker](worker.py) seals model, panel, software and source identities. It also checks the full document, last 4K and last 256 IDs before matching a row across both lengths and the two models. [The decomposition](decomposition.py) verifies the four terms at each document, each domain and each resampled mean. [Direct indexing](reproduce.py) recomputes 310 intervention and 180 reference estimates and intervals for language, or 432 estimates and intervals plus 30 correctness transition tables for answers.

## Reproduction

Run on the registered CPU environment in a checkout containing this exact release. Paired source commitments are below. The endpoint reports, step-512 files, sidecars and configurations matched the corresponding [historical inventory](../../../results/icml2027/qualification/optimizer-17.json). All 45 generated tests passed. No human or machine decision about the architecture follows from the tests.

| Packet | Expected SHA-256 |
|---|---|
| generation | `724c379e1c458a3952d175a42ad0ffa7dd37dc1abf6acc03711fcd9e2134de2a` |
| 4096 | `abfef9c0fbf4b9444ce4d5c2edd1a105cf49ac14a23a263df5e0993504d7e126` |
| 16384 | `1671fc5f7d177c9f976eada51803e5b7d0dfcf118db2f751241819885a89de85` |
| base4096 | `38b9aa43e1249f71f7745f1ef23b0d43225ba59a6e2e40a685194f2c0936808b` |
| base16384 | `8fa0448cad273b6fe2a824bed48bae33e9b807ec6b033bcb13cc4ce6d6e6313d` |

Set `DATA` to the established development root and `PRIVATE` to an empty owner-only directory outside the repository, models and input data. Use absolute paths. The two checkpoint variables must point to the original authenticated step-512 payloads. For a restart use the same packet and arguments with `--resume` and the last externally recorded progress digest. Never accept a digest just because it appears in the progress file.

```bash
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -m pytest -q --import-mode=importlib experiments/icml2027/ar_effect/tests
python -m ar_effect.worker identity generation 4096 16384 base4096 base16384
python -m ar_effect.worker run generation --data "$DATA" --out "$PRIVATE/generation" \
  --expected 724c379e1c458a3952d175a42ad0ffa7dd37dc1abf6acc03711fcd9e2134de2a \
  --checkpoint "$S30"
```

For language repeat `run` for 4096 and 16384 with S30, then base4096 and base16384 with S29. Substitute the corresponding `--expected` value and packet directory. Record each `complete` digest independently. The generation and language reviews are separate.

```bash
python -m ar_effect.worker review generation --data "$DATA" --out "$PRIVATE/answers.json" \
  --expected 724c379e1c458a3952d175a42ad0ffa7dd37dc1abf6acc03711fcd9e2134de2a \
  --packets "$PRIVATE/generation" --complete "$GENERATION"
python -m ar_effect.reproduce --aggregate "$PRIVATE/answers.json" --digest "$ANSWERS" \
  --packets "$PRIVATE/generation" --complete "$GENERATION"

dirs=("$PRIVATE/4096" "$PRIVATE/16384" "$PRIVATE/base4096" "$PRIVATE/base16384")
pins=("$S30_SHORT" "$S30_FULL" "$S29_SHORT" "$S29_FULL")
python -m ar_effect.worker review 4096 16384 base4096 base16384 \
  --expected abfef9c0fbf4b9444ce4d5c2edd1a105cf49ac14a23a263df5e0993504d7e126 \
    1671fc5f7d177c9f976eada51803e5b7d0dfcf118db2f751241819885a89de85 \
    38b9aa43e1249f71f7745f1ef23b0d43225ba59a6e2e40a685194f2c0936808b \
    8fa0448cad273b6fe2a824bed48bae33e9b807ec6b033bcb13cc4ce6d6e6313d \
  --packets "${dirs[@]}" --complete "${pins[@]}" --data "$DATA" --out "$PRIVATE/text.json"
python -m ar_effect.reproduce --aggregate "$PRIVATE/text.json" --digest "$TEXT" \
  --packets "${dirs[@]}" --complete "${pins[@]}"
```

The `ANSWERS` and `TEXT` pins come from the corresponding review output. Repeat each review to a fresh path and compare bytes before reporting. Keep every packet, prompt, target and individual decision private. Report ordinary text only when all four text packets have passed.
