# F2 against Qwen3.5-4B on identical text

## All four readers at 10 billion positions

The [final comparison](evidence/all-11778.json) measures identical target bytes on 16 texts with a 4K limit, averaging domain ratios with equal weights. Lower is better. Qwen3.5-4B still leads every reader on every text.

| Model | Native bits/byte | Online cache | Native gap to Qwen [paired 95%] |
|---|---:|---:|---:|
| Qwen3.5-4B | 0.56448 | 0.56319 | Reference |
| F1 | 1.28980 | 1.15781 | +0.72532 [0.60485, 0.88581] |
| F2 | 1.29786 | 1.16315 | +0.73338 [0.62283, 0.88956] |
| H1 | 1.32760 | 1.20099 | +0.76312 [0.65668, 0.89941] |
| H2 | 1.36405 | 1.21836 | +0.79957 [0.68143, 0.95562] |

F1 minus F2 was −0.00807 [−0.03432, +0.00520]. Their ordering on these 16 texts remains uncertain. F2’s [native gap](TRAJECTORY.md) decreased on all 16 since step 9,728. The mean reduction was 0.05797 [0.04378, 0.08566]. With the online cache on both sides the remaining gap was 0.59995 [0.50114, 0.72369]. See the [ordinary 16K panel](../terminal_cost/README.md) for the separate 256-document comparison at equal training cost.

## All four readers at step 11,650

On the [same 16 development texts](evidence/all-11650.json), Qwen3.5-4B beat every reader on every text. Each score averages the four domain ratios of total loss in bits to total UTF-8 target bytes. Lower is better.

| Model | Native | Online cache | Native difference from Qwen [paired 95%] |
|---|---:|---:|---:|
| Qwen3.5-4B | 0.56448 | 0.56319 | Reference |
| F1 | 1.29546 | 1.16171 | +0.73098 [+0.61056, +0.89426] |
| F2 | 1.30189 | 1.16632 | +0.73741 [+0.62670, +0.89680] |
| H1 | 1.33584 | 1.20759 | +0.77136 [+0.66386, +0.90982] |
| H2 | 1.37066 | 1.22269 | +0.80618 [+0.68481, +0.96702] |

F1 minus F2 was −0.00643 [−0.02945, +0.00559]. The tiny 4K panel leaves the order uncertain. F2 led on the separate [ordinary 16K evaluation](../wide_language/TABLES.md), which uses a different population and token loss. H1 minus H2 here was −0.03482 [−0.06793, −0.01240].

[Score trajectory through step 11,650](TRAJECTORY.md) · [F2 measurements](evidence/f2-11650.json) · [Training record](../boundary_snapshot/evidence/F2-11650.json)

**Qwen3.5-4B still led on all 16 texts.** F2 narrowed its native gap on all 16 between steps 9,728 and 11,650. Its mean improvement was 0.05394 bits per UTF-8 target byte [0.03572, 0.08316]. The same small 4K panel is used repeatedly. No long-context inference follows from this comparison.

## Step 11,650 after 8,926,258,176 training positions

| Policy | F2 | F2 with pointer off | Qwen | F2 minus Qwen [paired 95% interval] |
|---|---:|---:|---:|---:|
| Native | 1.30189 | 1.40623 | 0.56448 | +0.73741 [+0.62670, +0.89680] |
| Online cache on both | 1.16632 | 1.20244 | 0.56319 | +0.60312 [+0.50388, +0.72846] |

With the online cache on both models the gap fell by 0.13429 [0.06961, 0.22024] at step 11,650. The cache narrows the gap more than the measured training improvement since 9,728. Those two effects share examples and can overlap. Comparison with the [context-length mixture](../context_mixture/README.md) requires different measurement panels. The two interventions should be evaluated separately.

## All four readers through 131K training

On the [same 16 texts](evidence/all-11394.json), native losses in bits per UTF-8 target byte were 1.30413 for F1, 1.30816 for F2, 1.34800 for H1, 1.38314 for H2 and 0.56448 for Qwen3.5-4B. Every reader trailed Qwen on every text. F1 minus F2 was −0.00403 [−0.02069, 0.00732], so this small panel does not resolve the order of the flat readers. H1 minus H2 was −0.03514 [−0.06496, −0.01246].

This panel fixes the original byte sequences at 4K. The [ordinary 16K comparison](../wide_language/README.md) scores 256 different evaluation units in nats per token. The F2 record and Qwen measurements below reproduced exactly when the three remaining readers were added.

## Step 11,394 after 7,852,516,352 training positions

| Policy | F2 | F2 with pointer off | Qwen | F2 minus Qwen [paired 95% interval] |
|---|---:|---:|---:|---:|
| Native | 1.30816 | 1.41378 | 0.56448 | +0.74368 [+0.63020, +0.90524] |
| Online cache on both | 1.17416 | 1.21202 | 0.56319 | +0.61097 [+0.50877, +0.73995] |

Keeping the native pointer reduced F2 loss on all 16 texts, averaging 0.10562 [0.04132, 0.27033]. Applying the same online cache to both models narrowed their gap by 0.13271 [0.06764, 0.21948]. The online cache exploits tokens already seen in the prefix. It is an inference control. The result cannot establish a benefit from remote history or separate the effects of training duration and context length. See the [matched long-context comparison](../wide_language/README.md) for a separate test.

Rebuild the complete trajectory with `python -BS -m shared_stages.curve` from `experiments/icml2027`. The command checks the saved panel, the four policies on both models, the historical reference, and the F2 training gates.

## Previous comparison

[All four readers at 10,882](evidence/all-10882.json) · [Four-reader comparison](../stage_65/TABLES.md)

At the end of 65K training, F2 used 1.34122 bits per target byte. Qwen used 0.56448. Their gap declined by an estimated 0.01461 since step 9,728. The paired interval includes zero. The shared online cache reduced the gap by 0.14116 [0.07455, 0.23081] at the new checkpoint.

[Design](DESIGN.md) · [F2 at step 10,882](evidence/f2-10882.json) · [Earlier matched result](../shared_overlay/README.md) · [Training boundary](../boundary_snapshot/evidence/F2-10882.json)

## Step 10,882 after 6,778,774,528 training positions

All columns use bits per UTF-8 target byte, with lower scores better. Gaps subtract Qwen from F2. A positive reduction means the gap shrank since step 9,728 with the same policy on both checkpoints.

| Policy on both models | F2 | Qwen | Gap [95% interval] | Reduction since step 9,728 [95% interval] |
|---|---:|---:|---:|---:|
| Native | 1.341217 | 0.564480 | 0.776737 [0.658418, 0.948655] | +0.014614 [−0.000020, +0.028663] |
| Fixed half copy | 1.197842 | 0.574499 | 0.623343 [0.519039, 0.755698] | +0.008772 [−0.003529, +0.019244] |
| Online posterior | 1.198773 | 0.563194 | 0.635580 [0.529239, 0.773153] | +0.008830 [−0.003487, +0.019317] |

The native gap decreased on 11 documents and increased on five. By domain, the changes favoring F2 were +0.05377 in math, +0.01771 in QA, +0.00066 in English and −0.01368 in Chinese. Each domain has only four documents. A smaller gap under fixed copying partly reflects worse Qwen performance. See the complete record for the static midpoint, direct pointer ablations, signs and paired intervals. The F2-only report contains no imputed contrasts for other readers.

### What this measures

The audited tokenizers agree for each full string, prefix and continuation. Each text has 3,840 context tokens and 256 targets. The suffixes total 15,312 bytes. We reused the frozen reference cross-entropies and verified the earlier panel. All methods predict before observing the current label. Each resample of whole documents recomputes its domain byte totals. Average four domain rates equally across 10,000 shared resamples at seed 42.

The width of **evaluation stays at 4K** while training context and cumulative positions change together. The small development panel was used before. It cannot establish abilities on long, unseen contexts or support a checkpoint promotion. F2 is a 200.7M development model. The common external cache gives no evidence for a learned advantage over the reference.

### Reproduction

From `experiments/icml2027`, run the synthetic checks with PyTorch and NumPy. Use the registered Python paths and one CPU thread. The measurement commands also require the authenticated model store, the historical same-text archive, both tokenizers and the original overlay receipts. Keep per-document outputs private.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider --import-mode=importlib shared_stages/tests
args=(--pilot "$PILOT" --primary "$PRIMARY" --step 10882)
boundary=e76c64c4dbc1832f64c345353fbf61b9f9f5174575906b614906b199862b2b01
receipt=ccd8dffe6b04271d44556529d6b2a06af06d34ae96a108b69f6c619081f2b334
function same_text_cpu {
  python -B -c 'from historical_reader import launch; import sys; launch(["-m",*sys.argv[1:]])' "$@"
}
same_text_cpu shared_stages.capture "${args[@]}" --base "$BASE" --arm F2 \
  --boundary "$boundary" --folder "$PRIVATE/shared-stage-F2-10882" --root "$ROUND_FOUR"
same_text_cpu shared_stages.paired "${args[@]}" --base-dir "$BASE" \
  --archive "$PRIVATE" --overlay "$OVERLAY" --boundaries "$boundary" \
  --receipts "$receipt" | cmp - shared_stages/evidence/f2-10882.json
```

For an existing archive, omit `--root` from capture and supply the witnessed `--receipt`. Check the final printed receipt against the expected digest. The paired command accepts either F2 alone or all four boundary pins and receipts in F1, F2, H1, H2 order. The historical observer uses two internal stream names for the native and pointer-disabled layouts. The boundary pin and loaded checkpoint independently identify every model.
