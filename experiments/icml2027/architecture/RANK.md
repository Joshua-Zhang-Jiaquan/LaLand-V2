# How much of binding accuracy comes from source position?

This synthetic diagnostic extends the [distinct-token control](BINDING.md). It changes no deployed model or training recipe. Both runs use seed 740, the same 400 optimizer updates, and the same 128 synthetic evaluation streams. The original 52,961-parameter model reproduced every recorded number. Sharing the two sets of source-position and destination-to-source biases reduced the model to 51,425 parameters. This alternative was trained from scratch and also changes the gradients reaching the shared network.

For the two lexical comparisons the same trained weights receive two pages ranked by [prefix overlap](LEXICAL.md). The intervention uses the model's existing page override for the last query. Only the 480-token clean prefix is used to find these pages. The diagnostic uses gold page IDs solely for scoring and two explicit oracle controls. In each oracle pair the other page is the highest ranked distractor from the model's live query. It can differ from the second lexical match.

## Original layout

All entries are counts out of 128. The evidence column splits first versus second page hits. The exact column splits correct four-token replies by the rank of the evidence page.

| Weights | Last query | Evidence first / second | Exact first / second | Total exact |
|---|---|---:|---:|---:|
| Original | Live | 84 / 31 | 84 / 0 | 84 |
| Original | Uniform lexical | 128 / 0 | 128 / 0 | 128 |
| Original | Boundary-weighted lexical | 128 / 0 | 128 / 0 | 128 |
| Original | Oracle first | 128 / 0 | 128 / 0 | 128 |
| Original | Oracle second | 0 / 128 | 0 / 1 | 1 |
| Shared positions | Live | 35 / 28 | 7 / 8 | 15 |
| Shared positions | Uniform lexical | 128 / 0 | 112 / 0 | 112 |
| Shared positions | Boundary-weighted lexical | 128 / 0 | 108 / 0 | 108 |
| Shared positions | Oracle first | 128 / 0 | 46 / 0 | 46 |
| Shared positions | Oracle second | 0 / 128 | 0 / 46 | 46 |

Sharing the learned positions makes page swaps symmetric here. It also removes a useful rank prior and changes the learned router. Live accuracy drops to 15/128. The smaller model still depends on the distractor. Disabling copy yields 0/128 for either model, including with the correct first page.

## Source offsets

A stronger challenge shifts each potential source key and its four-token value together within the source page. Independent shifts of one to four tokens keep the 12-token span contiguous. The generator leaves query boundaries, answer tokens and evidence page identities unchanged. The model receives no shift information. Neither model trained on these shifts.

**Every condition produced 0/128 exact matches** after shifting the source. Both lexical variants still returned the correct first page on 128/128. The original live router returned 15 first and 12 second, while the shared model returned 8 first and 8 second. This demonstrates a strong reliance on fixed source slots. Perfect lexical page recall on this generator cannot establish general binding.

The comparison is exploratory, single-seed and limited to a 512-token synthetic task. A future diagnostic could randomize source alignment during training and measure accuracy on unseen shifts. Keep the failure above visible when assessing any replacement.

## Reproduction

Use the [architecture environment](README.md) on CPU. The script refuses to overwrite an existing result. Aggregate [original](evidence/rank_untied.json) and [shared](evidence/rank_tied.json) records include first-token loss and per-token accuracy.

```bash
python experiments/icml2027/architecture/tests/rank_probe.py --out original.json
python experiments/icml2027/architecture/tests/rank_probe.py --tied --out shared.json
python -m pytest -q experiments/icml2027/architecture/tests/test_rank_probe.py
```
