# Nex-N3 H/L pilot and FP8 trial

Updated 2026-12-25 14:40 UTC · [Pilot audit](../hl-nex-pilot/REVIEW.md) · [H contribution tests](../hl-nex-controls/README.md) · [FP8 method](../../experiments/hl-nex-pilot/fp8/README.md)

## Main training

The eight-H100 BF16 pilot is **in progress**. It has logged **2,031 of 3,815 steps (53.24%)**, covering 1,064,828,928 positions. Step **2,000** is the latest verified checkpoint. Both weight files and all eight optimizer shards passed SHA-256 checks. The last 50 updates averaged 36,078 positions/s and 3.77359 training CE.

| Step | English | Chinese | Math | QA | Mean development CE |
|---:|---:|---:|---:|---:|---:|
| 250 | 6.347944 | 7.579424 | 5.286824 | 4.339130 | 5.888330 |
| 500 | 5.592626 | 6.738415 | 4.417971 | 3.504662 | 5.063419 |
| 750 | 5.194075 | 6.219870 | 4.019247 | 3.105616 | 4.634702 |
| 954 | 4.982557 | 5.866094 | 3.777297 | 2.841354 | 4.366825 |
| 1,000 | 4.936480 | 5.782212 | 3.733838 | 2.806482 | 4.314753 |
| 1,250 | 4.715024 | 5.459468 | 3.513300 | 2.585099 | 4.068223 |
| 1,500 | 4.564502 | 5.233174 | 3.378185 | 2.474428 | 3.912572 |
| 1,750 | 4.429114 | 5.039615 | 3.251632 | 2.363250 | 3.770903 |
| 2,000 | 4.350473 | 4.931485 | 3.192486 | 2.335727 | 3.702543 |

The [per-update export](updates.csv) counts each position once and marks coverage by the latest verified save. L-only training ended at step 954. Later rows include extra training positions, so the change in development CE cannot isolate H's effect. QA is language modeling loss on QA text.

## Separate FP8 training trial

The paired BF16 and FP8 trial is **stopped before both arms completed**. Each arm starts from the same step-1,250 H/L weights, optimizer, random state and data cursor. Both train through step 1,274. The comparison excludes four warmup steps per arm, scores both end states with the same BF16 evaluation path, and leaves the main run untouched.

No validated paired FP8 result is available at this snapshot. CPU emulation cannot establish native GPU speed or memory savings.
