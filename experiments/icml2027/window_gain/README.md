# How much does a longer window help?

[All stages](SUMMARY.md) · [Study design](DESIGN.md) · [Distance audit](../literal_control/README.md)

At step 11,778, F2’s loss rose by **0.01255 nats per target** [−0.02599, +0.03914] when using 524K instead of 4K on the 40 packed histories. Its 16K gain on 256 ordinary documents was +0.00117 [−0.00657, +0.01052]. The intervals include both signs. All four readers found every original planted fact beyond 262K. The replacement value is local, and the [opening exchange](../remote_endpoint/README.md) asks whether the older history helps with continuation.

## The first 65K qualification

[Matched development results by stage](SUMMARY.md) · [Current training record](../../../results/icml2027/cycle-four/README.md)

The [step 8,954 replay](evidence/windows-8954.json) covers four separate 200.69M-parameter readers trained to 4,757,120,000 positions each. Each reader completed 120 updates at 65,536 tokens after the short-context stage. The [comparison](DESIGN.md) concerns development performance at one checkpoint and one training seed. The formal end-of-stage review is later.

| Reader | Constructed 65K NLL | 4K minus 65K NLL [95% interval] | Ordinary 16K NLL | Injected exact / removed | Revised latest / stale |
|---|---:|---:|---:|---:|---:|
| F1 | 4.98525 | −0.03211 [−0.04743, −0.01924] | 3.96799 | 40 / 0 | 24 / 16 |
| F2 | 4.93926 | −0.02989 [−0.04603, −0.01612] | 3.94980 | 40 / 0 | 24 / 16 |
| H1 | 5.24273 | −0.06015 [−0.07976, −0.04238] | 4.16869 | 40 / 0 | 31 / 9 |
| H2 | 5.29474 | −0.04839 [−0.06610, −0.03279] | 4.22473 | 40 / 0 | 35 / 5 |

F2 beats F1 by 0.04599 nats [0.02651, 0.06614] on the full constructed windows. Its **additional gain from increasing context** differs from F1's by just 0.00222 [−0.00243, 0.00674]. Every reader scores worse with the full window than with the same suffix and 4K input. For the primary F2 comparison, each 32-token block's first prediction shows a gain of 0.02639 nats [−0.02138, 0.07059]. The interval spans both signs. A positive gain indicates lower loss at the longer input.

- The 40 constructed English and Chinese rows come from the [same-language packer](../../hl-block200/build.py). The 256 scored tokens always end the row. Among these 40 tails, only two lie within a single member extending into the remote portion. Thirty-seven have a final member of 256 through 4,096 tokens. One spans two members. No complete 65K crop comes from one member. These data measure interference in concatenated streams. The [matched donor diagnostic](../donor_65/DESIGN.md) tests sensitivity to the identity of the remote prefix.
- The separate ordinary 256-row panel uses 16K and 4K, even in the long stage. Its F2 advantage over F1 at 16K is 0.01818 [0.01064, 0.02564]. It is the original panel, distinct from the short-stage fresh panel.
- The 40 injected retrieval probes per arm use a separate transformation and gaps as small as 3,660 positions. All four readers recover every original and fail to recover it when removed. Revision accuracy still distinguishes the readers. No claim follows for tasks that require reasoning over unaltered long documents.

Each interval resamples whole rows within languages or domains, using the same 10,000 draws across readers. The unit is a constructed example, and several sources may contribute to one row. Selection and training-seed uncertainty remain unmeasured.

## Reproduction

Run from `experiments/icml2027` with this directory, `../hl-block200` and the repository root on `PYTHONPATH`. The locked aggregate contains the four checkpoint sidecar digests under `readers`. Set each shell variable to its corresponding digest. Use the private cycle-four root as `ROOT`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider window_gain/tests
python -B -m window_gain --root "$ROOT" --step 8954 --expected "$F1" "$F2" "$H1" "$H2"
```

The verifier links each step to the training cursor, recipe, data, release, private reports, original 16K anchor, hardware profile and execution digest. It recomputes every report from private rows, then pairs cases across readers. It does not read model payloads. Suffix commitments are independent of window length. Source and probe commitments bind the actual crop. Require matching suffix identities across steps and matching crop identities within each width before reporting a trajectory. The aggregate reproduced byte for byte.

## Later checks inside the 65K stage

[Step 9,088](evidence/ordinary-9088.json) scores the same 256 ordinary development suffixes at **16K and 4K** after an additional 134 training updates at 65K. Each domain contributes 64 documents. Positive differences favor the later checkpoint or the longer input, respectively. All intervals pair whole documents within domain using 10,000 draws. Repeated use of this panel makes the comparisons exploratory.

| Reader | 16K NLL | Improvement since step 8,954 [95% interval] | 4K minus 16K [95% interval] |
|---|---:|---:|---:|
| F1 | 3.95099 | 0.01700 [0.00476, 0.03021] | 0.00094 [−0.00817, 0.01192] |
| F2 | 3.93023 | 0.01957 [0.00675, 0.03334] | 0.00119 [−0.00794, 0.01219] |
| H1 | 4.15289 | 0.01580 [0.00260, 0.02912] | −0.00587 [−0.01601, 0.00610] |
| H2 | 4.21400 | 0.01073 [−0.00216, 0.02438] | −0.00598 [−0.01613, 0.00614] |

F2's paired 16K advantage over F1 is 0.02075 [0.01339, 0.02798]. The difference in benefit from adding prior context is 0.00025 [−0.00164, 0.00215]. This is consistent with an advantage in general prediction across both input lengths. The first statistic alone cannot establish retrieval from beyond 4K. More training positions, schedule changes and greater training width coincide here. This design does not separate their effects.

Use the following replay for each recorded intermediate step. The public check reconciles each reader with the [clock data](../efficiency_v4/README.md), verifies source and profile references and checks the contrasts by domain. It cannot regenerate private resampling intervals.

```sh
python -B -m window_gain.progression --root "$ROOT" --step 9088 > ordinary.json
cmp ordinary.json window_gain/evidence/ordinary-9088.json
python -BS window_gain/midcheck.py
```

## Initial 131K profile

The [four-reader replay](evidence/windows-11002.json) at 7,030,432,768 positions gives F2 the lowest ordinary 16K loss. The primary measure asks a different question. On the same constructed suffixes F2 scores 4.55296 with 4K and 4.57575 with 131K. Its advantage from adding history is **−0.02279** [−0.03694, −0.01048] nats per target. Its extra benefit relative to F1 is +0.00131 [−0.00305, +0.00560]. The long input hurts even though this model predicts better than F1 on that input.

All four readers correctly reproduce the 40 injected facts. After revision, H2 produces 35 latest and five stale answers. F2 produces 24 latest and 16 stale answers. These are recall diagnostics on a reused development panel. The paired [fixed-width comparison](../within_width/README.md) requires a second checkpoint at the same width.

The [public verification](panel_table.py) binds the observations to published checkpoint receipts. It checks the ordinary and constructed target commitments across steps, the prefixes within each width, the per-domain loss identities and the language totals for the facts. The historical training records are required to repeat the bootstrap.

~~~sh
python -BS window_gain/panel_table.py | cmp - window_gain/SUMMARY.md
python -B -m unittest window_gain.tests.test_summary
~~~
