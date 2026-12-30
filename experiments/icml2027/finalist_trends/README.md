# Phase C loss at matched training positions

The [1,152-update chart](trends-1152.svg) and [CSV](trends-1152.csv) extend the [original observations](trends-768.svg). The new [report](../../../results/icml2027/finalists/all-four-1152.json) preserves every original row. Its SHA-256 is `a88cabda279c548d96372e51b8796bb4a3c5e7a93f471c68e9eaba39cc4cff5a`.

[Source at update 768](../../../results/icml2027/finalists/all-four-768.json) · [SVG](trends-768.svg) · [Full precision CSV](trends-768.csv)

![Strict causal loss and the effect of extending the prefix from 4K to 16K for S27, S28, S30 and S37](trends-768.svg)

At **402,653,184 positions per model**, S37 had the lowest 16K loss at 5.42349 nats per token. All four models had lower loss at 4K on the same suffixes at each of the three checkpoints. The 16K difference between the two masked models narrowed from 0.00849 to 0.00158 nats per token.

## Reading the figure

The upper panel shows strict causal negative log likelihood. The lower panel subtracts each model’s 4K loss from its 16K loss on the same text. A positive gap means that the longer context increased loss. Each panel has its own linear scale. Lines connect measured checkpoints. The shaded row gives the signed difference between S28 and S27 at the labeled position counts because their curves nearly coincide.

Each update covers 524,288 training positions. The horizontal axes share the same positions. M denotes a million. S27 and S28 use masked decoding. S30 and the sparse S37 use autoregressive decoding. The multipliers count state updates within the model. Equal exposure can require different amounts of computation.

These means use seed 42 and the same 256 development documents. Each domain contributes 64 documents with 256 scored tokens per document. The aggregate reports do not provide sampling uncertainty or establish a causal benefit from extra state updates. These curves cannot establish exact answer recovery or select the confirmation pair.

## Reproduce the snapshot

Run from `experiments/icml2027` using Python 3.11 or later with its standard library. The first command checks the SVG and CSV byte for byte. Only the last command writes them.

```sh
python -BS -m finalist_trends
python -BS -m unittest discover -s finalist_trends/tests
python -BS -m finalist_trends --render
```

[The reader](records.py) pins the original [public progress export](../../../scripts/icml2027-finalist-progress.py) at update 768 by the raw report SHA-256 `e84d755dd639677a8d949f0eb960e17763706808cbbe9472554c8d6b4af2b70a`. It checks the exact four arms, each 128-update interval from step 512, the training clocks, and the 16K mean across the four domains. The CSV retains both NLLs, their unrounded difference, trainer hours and the three record digests per checkpoint. New intervals append four rows in the same order.

## Add a later public snapshot

Obtain the SHA-256 separately from the reviewer of the new canonical JSON. Set `REPORT` and `SHA256` to that report path and digest. Every new report must preserve the study metadata and all rows from updates 512, 640 and 768. The last shared update may be any multiple of 128 from 896 through 2,048. The step in each output filename preserves earlier versions.

```sh
python -BS -m finalist_trends --source "$REPORT" --sha256 "$SHA256" --render
python -BS -m finalist_trends --source "$REPORT" --sha256 "$SHA256"
```

For intervening published snapshots after 768, supply each earlier path and its separate digest with `--prior` in chronological order. This also checks all intervening rows and their source digests. The tool reads only the explicitly identified reports and the pinned baseline.

```sh
python -BS -m finalist_trends --prior "$PREVIOUS" "$PREVIOUS_SHA256" \
  --source "$REPORT" --sha256 "$SHA256" --render
```

The public check relies on the upstream review for document matching, checkpoint measurements and authentication. It never reads a model or case records.
