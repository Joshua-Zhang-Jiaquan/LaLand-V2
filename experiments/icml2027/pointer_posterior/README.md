# Two sparse copy predictions can share one decoder

**Equal weighting is the strongest simple control to take forward.** On F2 at step 8,834, the shared equal mixture improved 16K development loss by **0.01072 nats per target** over the fixed cue rule. F1 improved by 0.01092. Updating the weights across an entire 256-token suffix helped less than equal weighting on both readers. Resetting the update every 32 tokens has a slight point advantage over equal weights. Its paired intervals include zero.

[Registered question](DESIGN.md) · [Training qualification](training.json) · [F1](evidence/f1-8834.json) · [F2](evidence/f2-8834.json) · [Matched effects](evidence/paired.json) · [65K transfer results](long/README.md) · [Matched 16K versus 65K results](crop/README.md)

![Paired document gains for F1 and F2](../pointer_figure/pointer-8834.svg)

[Machine-readable contrasts](../pointer_figure/pointer-8834.csv)

## What changed

Keep the model, vocabulary logits and cued neural decoder fixed. Present two sparse address pairs to the aligned pointer, one cued and one native. Each produces a normalized copy contribution with its own agreement-adjusted gate. Their vocabulary contributions share the same distribution. This differs from [mixing two full neural predictions](../address_state/README.md). No parameters were added or fit. The second pointer has no influence on the main hidden state.

The posterior updates its log odds only after the scored token has been revealed. The two comparison policies use fixed equal weights or restart from equal weights at every block. The posterior's regret bound against the better of the two fixed branches for a suffix does not give a bound against mixing them at every prediction. The equal mixture can benefit when the more useful address changes within the suffix.

## Development results

All rows score the final 256 targets of 236 documents, with 59 documents per domain. The original 4K crop and native outputs come from the authenticated panel. The new run reproduced the archived cued output and recomputed the two pointer channels with FP64 normalization conditional on the CPU BF16 model. The first row uses the original 4K deployment arithmetic. Lower negative log likelihood is better.

| Reader or rule | F1 | F2 |
|---|---:|---:|
| Archived 4K crop | 4.01162 | 4.00418 |
| Archived native 16K | 4.01679 | 4.01000 |
| Cued 16K, original arithmetic | 4.00972 | 4.00242 |
| Cued 16K, normalized | 4.00976 | 4.00246 |
| Alternate pointer alone | 4.01252 | 4.00609 |
| Two complete neural predictions, archived posterior | 4.00207 | 3.99427 |
| One decoder, 256-token posterior | 4.00060 | 3.99348 |
| One decoder, equal weighting | 3.99883 | 3.99174 |
| One decoder, 32-token reset | 3.99825 | 3.99130 |

Each contrast subtracts the second loss from the first. A positive difference favors the second rule. Intervals are percentile estimates from 10,000 paired document resamples stratified by domain, with seed 42.

| Contrast | F1 [95%] | F2 [95%] |
|---|---:|---:|
| Cue minus 256-token posterior | +0.00916 [0.00446, 0.01546] | +0.00898 [0.00440, 0.01519] |
| Equal minus 256-token posterior | −0.00176 [−0.00355, −0.00023] | −0.00174 [−0.00355, −0.00018] |
| Reset minus 256-token posterior | −0.00235 [−0.00358, −0.00132] | −0.00218 [−0.00336, −0.00115] |
| Cue minus equal | +0.01092 [0.00618, 0.01688] | +0.01072 [0.00605, 0.01660] |
| Equal minus reset, exploratory | +0.00059 [−0.00027, 0.00147] | +0.00044 [−0.00050, 0.00135] |
| Archived 4K minus equal, exploratory | +0.01278 [0.00652, 0.01994] | +0.01244 [0.00644, 0.01939] |

The F2 primary comparison was cue minus the 256-token posterior. It passed. That posterior also improved over the archived crop and native reader. The two feedback criteria failed. The registered static control outperformed the persistent posterior on both models. With equal weights the cue-relative gain was positive in every domain on both readers. The paired gain on F2 minus that on F1 was **−0.00020 [−0.00079, +0.00034]**. This provides no evidence that the effect requires F2's second query. The direct reset comparison and additional control contrasts were specified after inspecting the F2 aggregate. They are exploratory.

On F2, the posterior improved 79 documents, worsened 127 and tied on 30 versus the normalized cue. The equal mixture improved 119, worsened 87 and tied on 30. These counts make the distinction between the mean and a typical document important. The four domains, fixed teacher-forced targets and one seed are reused for development. There is no independent confirmation or generation result.

## Verification and cost

Each reader changed 713 of 1,888 block address pairs, affecting 206 documents. Untouched blocks produced identical branch losses. One eight-block decoder call and four 64-row vocabulary projections were recorded per suffix, totaling 60,416 projected rows per reader. At most 22,816 additional historical token slots are logically needed across all redirected blocks. This implementation rebuilds all eight blocks when any pair changes, so it actually reconstructs 1,648 blocks and 79,104 values including the recent pages. The logical count does not establish a latency or accelerator-memory benefit.

The training check used three preselected training inputs per reader. It independently reconstructed addresses and pointer terms, compared dense and sparse probability calculations and changed current and future tokens before checking the earlier trajectory and distribution. The paired study re-ran the archived checks in the original domain and document order. Both single-reader summaries and the joint report reproduced byte for byte. The only new public records are aggregates. For the test at 65K, the cue, native and crop controls all use the same high-precision normalization.

## Reproduce

Use the original private artifacts and [historical reader](../historical_reader/README.md). Set `ROOT` to the round-four training workspace, `PILOT` to the bound pilot and `ARCHIVE` to the private folder containing both cue and shared-pointer archives. Run from `experiments/icml2027` with one CPU thread. The command for each fresh collection omits `--receipt` and `--replay` and requires a new destination. For partial recovery use the last authenticated prefix receipt.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m historical_reader pointer_posterior.qualify --root "$ROOT" --pilot "$PILOT" | cmp - pointer_posterior/training.json
for arm in F1 F2
do
    aggregate="pointer_posterior/evidence/${arm,,}-8834.json"
    receipt=$(python -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$aggregate")
    python -B -m historical_reader pointer_posterior.panel \
        --root "$ROOT" --pilot "$PILOT" --archive "$ARCHIVE" --arm "$arm" \
        --private "$ARCHIVE/prob-2ptr-$arm-8834" --receipt "$receipt" --replay | cmp - "$aggregate"
    if [ "$arm" = F1 ]; then first=$receipt; else second=$receipt; fi
done
python -B -m historical_reader pointer_posterior.paired \
    --root "$ROOT" --pilot "$PILOT" --archive "$ARCHIVE" \
    --first "$first" --second "$second" | cmp - pointer_posterior/evidence/paired.json
```
