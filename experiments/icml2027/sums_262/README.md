# What happens after the reader finds both operands?

[Protocol](DESIGN.md) · [Retrieval and generation](TABLES.md) · [Which digit failed?](../digit_loss/TABLES.md) · [Assignment with the answer set supplied](../answer_assignment/TABLES.md)

F2 led F1 on [ordinary development text](../wide_language/TABLES.md) at update 11,650 by 0.01436 nats per position. On **two distant operands**, F1 was better at predicting the first answer digit. The two tasks reward different behavior. Each reader here saw 262,144 positions, with evidence-to-query page gaps of 137,920 to 255,552. These results cannot establish arithmetic beyond a 262,144-token gap.

| At the same update and on the same 40 development families | F1, one query | F2, two queries |
|---|---:|---:|
| Both evidence pages selected | 160/160 | 160/160 |
| First digit correct without help | 114/160 | 81/160 |
| First error at digit one, two or three | 46, 81, 25 | 79, 77, 4 |
| All three digits correct | 8/160 | 0/160 |
| Families with all four sums exactly correct | 2/40 | 0/40 |
| All four leading digits uniquely ranked first in separate four-choice questions | 22/40 | 15/40 |
| Correct one-to-one matching given the four leading digits | 40/40 | 39/40 |

The eight F1 successes came from two backgrounds. The 95% paired interval for F2 minus F1 exact accuracy extends from −12.5 to 0 percentage points. All first errors with the intact models were digits. F2 lost 0.3730 nats on the first digit. Of this difference 0.1549 comes from probability assigned outside the four family digits within the ten digits, and 0.2182 from ranking the correct digit within those four. Producing a digit at all differed by less than 0.0002 nats. These terms depend on the nesting in the [error analysis](../digit_loss/DESIGN.md).

## What the interventions support

* Disabling linear memory at inference lowered first-digit accuracy by 15.625 points for F1 and 13.750 for F2. The intact readers saved 0.2453 [0.1564, 0.3321] and 0.4741 [0.3494, 0.6089] nats respectively. Whole-answer improvements were 0.625 and 0 points. An ablation can create inputs outside the training distribution.
* Disabling sparse lookup and copying together left zero correct first digits in both models. These data do not isolate the effect of sparse lookup without the accompanying change to the linear history. Removing only the pointer preserved F1's first-digit count and lost all eight full answers. The tiny number of successful families limits interpretation.
* An offline scorer given the four correct leading digits can score all 24 permutations. Each digit occurs once in each candidate assignment, so an additive preference for a digit shared across the four prompts cancels. Assignment loss rose from 0.0814 to 0.2971 nats for F1 and from 0.2332 to 0.4330 for F2 with linear memory disabled. The full models preserve information about which edited prompt goes with which answer. At inference, a user supplies one prompt and no answer set. Joint matching gives the scorer additional information that the reader did not have during generation.

The first-error and matching analyses were designed after seeing the F1 summary and before the F2 summary. All results are exploratory. Intervals resample whole families within each language on a single training seed. They omit training variation and have no multiple-comparison correction. The original analysis used resampling seed 2027 and both follow-ups used 42. Only the arithmetic protocol used model inference. The follow-ups regraded those saved predictions.

## Interactive view

Run `python -BS -m sums_262.display > comparisons.html` from `experiments/icml2027`. Open the file offline and choose any of the six recorded conditions. Each bar uses the original 160 prompts as its denominator. The table below uses all 40 families, with credit split for tied assignments. The page contains only aggregates and uses CSS for switching between conditions.

## Reproduction

Run from `experiments/icml2027`. These commands regenerate the tables from aggregate evidence with Python's standard library.

```bash
set -eo pipefail
python -BS -m sums_262.table --f1 a06093aee30de49c35b996691d672d34015d4821690ce2a38790f8de0862fb70 --f2 16cdf9b804747ca8bebf6e546bb051cff02b2e6ccd9b449879f599dca91d2aed --pair daa1084562d1cbafc446531ff16c642a9447636a260432544fba289e97acb113 --boundary-f1 80638546077e02cbd4b681636d75250d03f12bac88c60522ae065aed1477c5dc --boundary-f2 52421238a8b26aaef92d60b05bcb4845a1b5ec27eeacf219faeadd31c4c11f9d | cmp - sums_262/TABLES.md
python -BS -m digit_loss.report --sha256 50784f11d38955ccf1dc7892e5b1c5edb4ccc798c55c5f36bbfe53915404828b | cmp - digit_loss/TABLES.md
python -BS -m answer_assignment.report --sha256 365a4d56524a6848a684018d3164eab23caf947922c1f706d81adde4a2512c3b | cmp - answer_assignment/TABLES.md
```

For the private replay, follow the [distant sums setup](../distant_sums/README.md) with the [matching reader version](../historical_reader/README.md). Use `--span 262144`, each [boundary payload digest](../boundary_snapshot/evidence/), and panel `c3524ad79914e1c355aeadae5d1fdc4608aaf789bca5cfd71e58e195dedf1768`. Verify each reader independently and then replay F2 with F1 as its base. The two family folders below contain the bound predictions, without any held-out data. With the approved development root in `PILOT`, use the same environment for both regradings.

```bash
run_reader() {
  python -B -c 'from historical_reader import launch; import sys; launch(["-m", *sys.argv[1:]])' "$@"
}
run_reader digit_loss.replay --pilot "$PILOT" \
  --f1 "$F1_FOLDER" sums_262/evidence/F1-11650.json a06093aee30de49c35b996691d672d34015d4821690ce2a38790f8de0862fb70 \
  --f2 "$F2_FOLDER" sums_262/evidence/F2-11650.json 16cdf9b804747ca8bebf6e546bb051cff02b2e6ccd9b449879f599dca91d2aed | cmp - digit_loss/errors.json
run_reader answer_assignment.replay --pilot "$PILOT" \
  --f1 "$F1_FOLDER" --f2 "$F2_FOLDER" \
  --errors-sha256 50784f11d38955ccf1dc7892e5b1c5edb4ccc798c55c5f36bbfe53915404828b | cmp - answer_assignment/results.json
```

Independent replays reproduced the single-reader summaries. The two aggregate regradings each agreed byte for byte across two invocations. These checks establish consistency of the stored predictions. Repeating generation from fresh weights was outside this analysis.
