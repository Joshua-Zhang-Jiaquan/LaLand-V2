# What failed when the reader saw a 65K history?

F2 incurred 0.02958 nats of extra loss when the input grew from 4K to 65K in the CPU replay. Giving the long writer **only the addresses selected by the 4K reader** recovered 0.03085 nats [0.01709, 0.04647]. Its residual advantage over cropping was 0.00128 [−0.00065, 0.00334]. This makes the sparse address decision a strong target for repair on these examples. [A fixed rule](../cued_65/README.md) tests whether the query itself can tell when to retain remote addresses.

## What happens if only the distant text changes?

The [experiment](DESIGN.md) holds the final 4,096 tokens fixed and exchanges the earlier 61,440 tokens between same-language partners. Both directions of each exchange form a single unit for uncertainty. The [aggregate](evidence/f2-8954.json) covers all 40 constructed English and Chinese rows and 10,240 target positions for the seed-42 reader at step 8,954. Use 10,000 paired bootstrap draws stratified by language over 20 reciprocal pairs.

| NLL difference, nats per target | Mean | Paired 95% interval |
|---|---:|---:|
| Donated prefix minus original | 0.000002 | [−0.009046, 0.008409] |
| Same, first slot of each block | 0.039469 | [0.009591, 0.075836] |
| Same, later 31 slots | −0.001271 | [−0.010872, 0.007713] |
| 4K minus original 65K | −0.029575 | [−0.044992, −0.015734] |
| 4K minus donated 65K | −0.029577 | [−0.040966, −0.019580] |
| 4K minus original 65K with 4K addresses | 0.001277 | [−0.000649, 0.003337] |

The primary identity effect is unresolved. Twelve of 20 pairs favored the original text. The sign-flip reference gave 1,048,166 extreme assignments out of 1,048,576. This reference assumes sign symmetry. The first-slot result is a secondary comparison. There are 320 first predictions and 9,920 later ones. Weighting by their frequencies nearly cancels the two estimates. Earlier text could affect the initial response while much of the later decoding is dominated by newly observed tokens. This experiment does not establish that mechanism.

## Pathway controls

| Contribution to 4K minus 65K loss on original prefixes | Nats per target | Paired 95% interval |
|---|---:|---:|
| Pointer interaction | −0.025511 | [−0.039803, −0.012595] |
| Address interaction with pointer off | −0.005114 | [−0.007835, −0.002433] |
| Linear access at fixed addresses | 0.001406 | [−0.001040, 0.004084] |
| Residual | −0.000356 | [−0.001081, 0.000465] |

These four terms add to the observed loss difference under the specified order of interventions. They share interactions and do not measure independent causal shares. The full-writer address comparison above is a separate contrast and must not be added to these four terms. Addresses changed on 170 of 320 blocks with the original prefix and 150 with donated text. The first token appeared among selected addresses on 98 original blocks, 93 donated and 92 cropped. Additional matches did not ensure lower average loss.

[Source membership](coverage.json) limits the conclusion. Only two ending members extended across the 4K boundary. One row ended in a shorter 222-token member, and the other 37 ended within a member covering the suffix but contained within 4K. These are packed rows. A swap can also disrupt topic continuity. CPU BF16 and the training-side GPU differed by at most 0.00424 nats per document on unmodified references. CPU and GPU means use separate implementations, and these comparisons use the CPU values throughout. This is a development intervention on one checkpoint, with no evidence of a general 65K effective context.

## Reproduction

Run from `experiments/icml2027` with the repository root, this directory and `../hl-block200` on `PYTHONPATH`. Use the existing private cycle-four and pilot roots, a fresh private directory outside the repository and the saved final receipt. The score files and row assignments must remain private. Restart with the last printed receipt if interrupted. The public replay was byte-identical on reaggregation.

```sh
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
args=(--root "$ROOT" --pilot "$PILOT" --private "$PRIVATE")
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider donor_65/tests
python -B -m donor_65.run "${args[@]}" > donor.json
cmp donor.json donor_65/evidence/f2-8954.json
receipt=$(python -BS -c 'import json; print(json.load(open("donor.json"))["receipt"])')
python -B -m donor_65.run "${args[@]}" --receipt "$receipt" --replay > repeated.json
cmp donor.json repeated.json
```
