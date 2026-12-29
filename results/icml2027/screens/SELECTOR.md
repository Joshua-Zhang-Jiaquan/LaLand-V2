# Frozen S17 with a second ID reader

A selector fitted on training records improved generated answers from 235/512 to 363/512 on the structured development panel. **It also made ordinary language prediction worse at both tested lengths.** The intervention is outside the 38-screen comparison. Keep its gains separate from the original single-lookup checkpoint.

The [frozen implementation](../../../experiments/icml2027/chain_dev/README.md) retains S17 at update 512 and its neural lexical route. A second CPU index independently proposes a protected pair of raw-ID pages. The selector uses the first page alone or both to align up to four answer slots. For valid address mass M the vocabulary output gets weight 1 − 0.5 M. Copy weights are halved. Prefixes, earlier clean blocks, reveal schedules and random seeds are matched. Neural execution used CPU BF16. There was no further training.

## Where generation changed

The [generation aggregate](selector-generation.json) uses 32 documents with 16 linked questions per document. Each comparison uses the entire generated answer. The paired intervals resample documents within strata 10,000 times. Each answer is part of one document.

| Task | Native exact | Mixed exact | Wins | Losses | Native first ID | Mixed first ID |
|---|---:|---:|---:|---:|---:|---:|
| Direct span | 122 | 124 | 2 | 0 | 123 | 124 |
| Related records | 0 | 119 | 119 | 0 | 4 | 119 |
| Latest revision | 113 | 120 | 8 | 1 | 119 | 120 |
| Arithmetic | 0 | 0 | 0 | 0 | 79 | 17 |
| Total | 235 | 363 | 129 | 1 | 325 | 380 |

The overall exact gain was 25.00 percentage points [23.63, 26.56]. Answer NLL fell from 3.0220 to 1.1925, a decrease of 1.8295 nats [1.6111, 2.1059]. Scoring only the first query per document gave 15/32 and 23/32. Almost the entire exact gain comes from eight related-record documents. Arithmetic first-ID accuracy fell sharply despite unchanged full-answer accuracy.

In the separate 40 single-key probes the native → mixed outcomes were 4 → 40 original, 0 → 0 evidence removed, 4 → 40 latest, 2 → 40 unrelated, 0 → 40 shifted source and 4 → 40 earlier query. These are matched variants of 40 bilingual cases. The original net improvement was 90 percentage points [80, 97.5]. [Synthetic layout changes](../../../experiments/icml2027/layout_transfer/README.md) and the [feature audit](../../../experiments/icml2027/order_ablation/README.md) limit any inference to these formats and lengths.

## Why the selector is unsuitable as a default

The [text aggregate](selector-text.json) scores the same 256-token suffix from 256 documents, with 64 each in English, Chinese, math and QA. The comparison changes four slots per 32-token block and includes the remaining 28 unchanged slots in the denominator. Positive means higher loss.

| Context | Penalty when the target is absent | Change when supported | Mixed − native NLL [paired 95%] |
|---|---:|---:|---:|
| 4K | +0.015762 | −0.007926 | +0.007836 [+0.003277, +0.011959] |
| 16K | +0.017500 | −0.011300 | +0.006201 [+0.000118, +0.011491] |

The change at 16K minus the change at 4K was −0.001636 [−0.006112, +0.001673]. The penalty on unsupported targets exceeded the gains on supported targets. At 16K all four domain point estimates worsened. Mixed minus native in nats was +0.0007 in English, +0.0087 in Chinese, +0.0094 in math and +0.0060 in QA.

The independent [abstention audit](../../../experiments/icml2027/selector_stability/README.md) replayed the same decisions. Requiring four complete proposals resulted in 364/512 and 40/40 net keys. Its text penalty is positive on the recorded panel, with sampling uncertainty around the lower bound. Requiring stability to every single visible-ID erasure retained the 119 indirect wins and rejected every one of the 240 single-key variants. This cost 77,568 additional address evaluations. Both comparisons are exploratory. The next control must share the actual selected pair, include index cost and measure text interference.

## Provenance and limitations

The [original run commands](../../../experiments/icml2027/chain_dev/README.md) require the private development packets. Both CPU launch sessions returned status 143 after writing completion receipts. The language verifier and the independent generation report each exited successfully, with the expected 256 documents, 512 linked questions and 240 single-key variants. An independent replay reproduced the aggregate abstention audit byte for byte. No per-query IDs, answers or prompts are included.

| Receipt | SHA-256 |
|---|---|
| Language completion | `b335667e5375508b7d390079750d090d4957f170fd3131351c6022e0f403c43b` |
| Generation completion | `02fe4077a4035a3cfca3db6495ab4b81b3e7866fc7880cc3b93e3b1696d62911` |
| Abstention audit | `ec97c5df22a7bb6ab649f13914e433341d06c0078a600614b5e6cdaf42326bbc` |

These measurements establish neither deployment speed nor generalization beyond 16K. The selector is excluded from the screen rankings and from the planned matched comparisons.

A subsequent [training-only abstention study](CALIBRATION.md) tested a conservative switch on a protected shared reader. The switch disabled copying on all 16,384 linked questions in the separate training packet. It does not revise the two-reader scores above.

The [one-pair follow-up](SHARED.md) now reproduces all binary answer outcomes with one shared history selection. Its answer NLL is higher. The additional index work and the pending natural-text contrast remain separate from this earlier result.
