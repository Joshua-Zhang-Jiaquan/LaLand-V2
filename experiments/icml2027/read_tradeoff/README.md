# Fewer neural reads with the same 65K token index

[Repeated measurement at 10,882](#end-of-65k-training) · [All endpoint estimates](train-10882.json)

A single neural read over 16K plus a 65K lexical index is a useful candidate for a hardware trial. Its language loss was 3.27881 on the continuous training panel. The full two-read F2 over 65K with the same lexical index achieved 3.27968. **The paired interval allows either model to win.** There is no established equivalence margin or measured end-to-end speedup.

[Prospective comparison](DESIGN.md) · [Training scores and audits](train-8954.json) · [Packed development results](PACKED.md) · [Development transfer plan](DEVELOPMENT.md) · [Query paths](../read_paths/RESULTS.md)

## Continuous training histories

Step 8,954, seed 42. All four neural variants use the same trained F2 weights and native, copy-enabled scores. The neural first-read intervention disables the three changes computed by the second query. The previous numerical audit independently compared that state to the one-round reader. Each lexical index sees the clean IDs in its own window, looks up exact continuations and updates the expert weights after observing each label.

| Neural input and queries | No index | 16K index | 65K index |
|---|---:|---:|---:|
| 16K, one | 3.63350 | 3.34023 | 3.27881 |
| 16K, two | 3.63357 | 3.34021 | 3.27883 |
| 65K, one | 3.63474 | 3.33335 | 3.27976 |
| 65K, two | 3.63460 | 3.33325 | 3.27968 |

The primary contrast subtracts full loss from reduced loss and keeps the index at 65K for both. Positive values mean the shorter configuration lost accuracy.

| Slots | Difference in nats per target | Paired 95% interval |
|---|---:|---:|
| All, primary | −0.00087 | [−0.00456, +0.00287] |
| First in each 32-token block | −0.02302 | [−0.07696, +0.01536] |
| Later | −0.00015 | [−0.00417, +0.00426] |

With one 16K read, extending only the lexical index from 16K to 65K reduces loss by **0.06141 [0.01347, 0.12347]**. At the same 65K index, enabling the second query at 16K has an estimated benefit of −0.000018 [−0.000220, +0.000189]. Giving this two-query reader 65K neural history instead of 16K changes it by −0.000850 [−0.004528, +0.002872]. Both intervals span zero. The two effects sum to the primary difference. The reverse order gives +0.000079 and −0.000947 with the same sum.

The 110 uninterrupted sequences form 55 reciprocal pairs with four domain weights retained in 10,000 bootstrap draws. These are previously selected training histories analyzed before their scheduled use. They cannot support a generalization claim. All 225,280 posterior losses agreed with an independent probability calculation to 4.45×10⁻¹⁵ nats or better. We checked all 56,320 visible-prefix lookups separately.

## What could cost less?

In each window, the short model consumes 16,384 neural input positions instead of 65,536 and issues one query per target block, down from two. Both compute full vocabulary probabilities at all 256 target slots. Both still index the complete lexical history. A streaming reader can amortize prefix work, so this difference cannot predict wall time. A fair benchmark would separate prefill and decode, compare the same input order and include retrieval, vocabulary and memory traffic.

## Reproduce

Use the same input roots and digests as the [eligibility analysis](../match_scope/README.md). The two studies share the authenticated scores of the native 16K and 65K query subsets. No case-level file is published.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m historical_reader read_tradeoff.run \
  --root "$CYCLE_FOUR" --pilot "$PILOT" --archive "$ARCHIVE" \
  --step "$STEP" --expected "$SOURCE_SHA256" \
  --profile-pin "$WINDOWS_SHA256" --paths-pin "$PATHS_SHA256"
```

## End of 65K training

At step 10,882, [all 12 configurations](train-10882.json) were replayed on the same 110 histories before their scheduled use in training. All use the frozen F2 weights and the original copy head. Losses are mean nats per target on the same 28,160 labels.

| Neural input and queries | No external index | 16K index | 65K index |
|---|---:|---:|---:|
| 16K, one | 3.47963 | 3.20952 | 3.15282 |
| 16K, two | 3.47967 | 3.20954 | 3.15283 |
| 65K, one | 3.48270 | 3.20450 | 3.15578 |
| 65K, two | 3.48275 | 3.20457 | 3.15586 |

Holding the 65K index fixed, one query at 16K minus two at 65K gives **−0.00304 [−0.00658, +0.00062]**. The difference is −0.04658 [−0.10305, −0.00617] at block starts and −0.00164 [−0.00490, +0.00165] elsewhere. The primary interval still includes zero. The shorter configuration benefits from extending the 16K index to 65K by +0.05670 [0.01174, 0.11517].

The primary difference can be obtained by adding the second query at 16K and then extending the neural prefix. The two loss reductions are −0.000016 and −0.003027. In reverse order they are −0.002964 and −0.000078. The standalone effect of the extra query remains uncertain at both widths. A separate [CPU measurement](../reader_cost/README.md) at step 8,954 found a shorter prefill on a generated request. No end-to-end H100 comparison has been made for these paths. Both readers still process the 65K index.
