# One serial implementation check on generated data

[Generated inputs](tests/generated.py) · [Phase records](generated.json) · [Next measurement](DESIGN.md)

All four readers processed a 16,128-position prompt and 256 accepted continuations in order. Every candidate ID, representative position, query code, input feature, winner and hit matched the batch reduction. Maximum absolute differences were 3.89 × 10⁻¹⁶ for the probability calculation and 8.88 × 10⁻¹⁶ nats for loss. The tests also alter future inputs and check the committed prefix.

These times are one process-CPU pass in milliseconds per generated request. Each column except Total shows a subset of the full work. The execution order was L, S, F, R. No inferential comparison follows from four measurements on the same artificial source.

| Reader | Projection of prompt | Index prefill | Candidate features | Feedback | Second retrieval | Total |
|---|---:|---:|---:|---:|---:|---:|
| L | 189.04 | 5.26 | 116.40 | — | — | 431.09 |
| S | 193.12 | 12.26 | 122.38 | — | — | 443.97 |
| F | 185.74 | 5.19 | 237.56 | — | 13.67 | 594.06 |
| R | 197.39 | 6.72 | 237.77 | 40.62 | 13.73 | 645.99 |

Projection of the prompt and preparation of the features together accounted for 67% of R's time. The native index required 7,424,072 bytes. Fixed arithmetic arrays occupied 2,314,544 bytes. The offline ID resolver and generated score dictionary used 992,280 and 97,280 bytes respectively. The latter depends on the synthetic vocabulary. These figures exclude process overhead, diagnostic storage, model execution, full-vocabulary scores and native top-16 selection.

Run `python -B -m sketch_clock.tests.generated` with the [documented settings](README.md) for four generated records. Expect different timings on each run. The archived JSON is the compact array of those four records, SHA-256 `2450109e0231c4b0b6f839dc079ac05a094f352626d467de13a1470997fc6cb6`.
