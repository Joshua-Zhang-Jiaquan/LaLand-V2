# Same frozen targets, fewer conversions

[Registered comparison](DESIGN.md) · [Recomputed totals](../reuse_summary/TABLES.md) · [Invoice](../reuse_account/TABLES.md) · [Previous complete updates](../graph_device/TABLES.md)

At 131,072 positions, replaying the teacher’s 31 continuation cuts reduced per-row wall time from **1,499.95 to 562.85 ms**. Refreshing decoder projections once per row reduced the corresponding decoder time from **2,825.58 to 2,778.82 ms**. Both changes passed on four of four boards and won all 16 paired windows for the native teacher and graph decoder comparisons. Cast-only also beat native, and capture beat cast-only on all four boards. Only the captured path and the refresh decoder advance to the joint comparison.

The teacher output matched the native target tensors byte for byte. The decoder matched the hidden states, attention mass, input derivatives and parameter gradients on the checked cuts, including after a weight change and restoration. These tests covered separate components. Activation lifetimes, communication and the slowest worker still determine complete update time. The timings cannot be combined into a new training rate.

## Reproduction

The eight independent workers ran the [published source](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/33d29fe788f25ac9c9120d9ba7242ffdef811c44a821433c0d5a1a6a458ed59c). The operator checked their identity, hardware, strict precision policy, wall clocks, payload digests and receipt chain back through the integrated decoder measurement. The anonymous [timing evidence](../reuse_summary/result.json) and [bill](../reuse_account/charges.json) suffice to recompute the decision and account. Two replays of the restricted bundle agreed on digest `36f3e5c1cebaf8e0e0dfce6a0de6c541c8806bcc8ef887599195c878e60de036`.

On CPU, start in `experiments/icml2027`. Use the same checkout and one thread.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
for d in encoder_unit refresh_unit reuse_summary reuse_device reuse_account
do
  python -B -m unittest discover -s "$d/tests"
done
SUMMARY=b1d3390e93e672ec6629bf2f434827abd190cd91c8ab819f42d95142b7aaa0e6
INVOICE=42d2c7c7ea3a93cd9b9755015dae403d59701eaf686085292399d6518b26d1b9
python -BS -m reuse_summary reuse_summary/result.json --sha256 "$SUMMARY" | cmp - reuse_summary/TABLES.md
python -BS -m reuse_account reuse_account/charges.json --sha256 "$INVOICE" \
  --summary reuse_summary/result.json --summary-sha256 "$SUMMARY" | cmp - reuse_account/TABLES.md
```

One allocation at priority 4 ran for 140 billed seconds, consuming 0.3111 H100-hours in diagnosis. No student trained in this study. No confirmation or test data were read.
