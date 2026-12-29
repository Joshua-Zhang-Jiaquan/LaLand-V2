# Does a recency feature discard the second page?

The [synthetic panel](../layout_transfer/README.md) was fixed in commit `b1e7831` before the [trained selector](../chain_transfer/README.md) ran on it. The [measured counts](../../../results/icml2027/screens/layout-panel.json) are four-ID addresses from the reader alone. No language model, target hint or model checkpoint participated. There are 16 independent families and 45 source and query placements per family per condition.

| Condition | First page | Both protected pages | Selected support |
|---|---:|---:|---:|
| Direct | 720 | 720 | 720 |
| Strong rival | 0 | 640 | 640 |
| Revised value | 720 | 720 | 720 |
| Stale record ranks first | 0 | 688 | 688 |
| Indirect | 0 | 720 | 360 |
| No evidence, all slots abstain | 720 | 720 | 720 |
| Strong rival without evidence, all slots abstain | 0 | 0 | 0 |

Each denominator is 720. On indirect prompts, the protected search found both required pages every time. The frozen selector discarded a required page 360 times. The gap against both pages was −50 percentage points [−75, −25] over 10,000 whole-family draws. The effect is exactly eight of 16 families at every layout. Lexical search with both original pages recovered zero of these indirect answers. A strong rival without evidence elicited a complete unsupported address in all 720 cases for the selected reader. The hidden foil itself was never copied.

## Diagnostic intervention

A [second, post hoc check](../../../results/icml2027/screens/layout-order.json) overwrote the single binary feature that tells the selector if the first retrieved page was written later than the other. The actual page order, positions, tokens, reader and 15 overlap features stay fixed. An independent implementation verifies the feature grid. The reader sees the original positions in both arms.

| Value given to the selector | Indirect | Strong rival | Stale first |
|---|---:|---:|---:|
| Observed | 360 | 640 | 688 |
| First page earlier | 720 | 640 | 688 |
| First page later | 0 | 640 | 0 |

The bit alone is sufficient to reverse the indirect result in this synthetic setting. Masking chronology everywhere could hurt actual updates. The next diagnostic fits a second selector on the same first training packet, with just this feature held at zero in fitting and application. Freeze the same first-only and both-page predictions and ridge penalty. Report all training packets and synthetic conditions including false commitments. Neither the feature intervention nor this proposed ablation enters model selection.

## Reproduction

Use the pinned private training-only coefficient file, with digest `be74079759d4e17ccda08e6b5d0e5a400008e422d5b2e5af77db06faf1120a70`. The first command reproduces the full panel, including the synthetic comparison reader. The second verifies both common methods before writing the intervention. Both commands require new output paths.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m layout_diagnosis.audit --mode panel --selector "$SEL" --out "$NEW_PANEL"
python -m layout_diagnosis.audit --mode chronology --selector "$SEL" \
  --panel "$NEW_PANEL" --out "$NEW_ORDER"
python -m pytest -q experiments/icml2027/layout_diagnosis/tests
```

The compact JSON file digests are `7263d41e5560646c9328309cd9ad1ad010bbfecb276871641fb1c6f63bd1b231` and `04cad2596c7742ad270160ca923543ef85e895a13e9e39b363fbb13967e4ccc2`. The original nine-way replay and two independent reruns of the same protocol produced identical panel bytes.
