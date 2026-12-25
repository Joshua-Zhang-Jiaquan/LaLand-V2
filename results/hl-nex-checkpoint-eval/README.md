# Nex-N3 checkpoint evaluation

The inventory contains 21 distinct saved states, including 8 training checkpoints. This snapshot includes retained states from the main training job, its foundation, and the matched L-only control. Probe and profile variants carry separate labels in the results.

Each evaluation uses the same 32 development windows and gives English, Chinese, math and QA equal weight in macro cross-entropy. Iterative H/L checkpoints are scored with full feedback and with the feedback gate disabled. FP32 CPU and BF16 H100 scores use separate precision labels.

| Backend | Completed checkpoints |
|---|---:|
| CPU FP32 | 11 / 21 |
| H100 BF16 | 11 / 21 |

[Complete panels and per-domain scores](scores.csv)
