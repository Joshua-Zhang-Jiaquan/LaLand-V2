# Distributed check for the combined training path

[Protocol](DESIGN.md) · [Mask reuse](../decoder_layout/README.md) · [Target offsets](../target_offsets/README.md) · [Single-process operator counts](../stream_joint/README.md)

The combined path matched the control on **two CPU Gloo ranks** across all four readers and both vocabulary replay modes. Eight comparisons cover 16 matched optimizer updates plus a replay of the second update after restarting each implementation. These are small generated fixtures. The original scheduled workers were left untouched.

| Reader | Paired modes | Global training rows per mode | Plans per rank, including restart | Observed shared layouts per rank |
|---|---|---:|---:|---:|
| [F1](F1.json) | cast, both | 8 | 6 | 68 |
| [F2](F2.json) | cast, both | 8 | 6 | 68 |
| [H1](H1.json) | cast, both | 8 | 6 | 68 |
| [H2](H2.json) | cast, both | 8 | 6 | 68 |

Each global update has three ordinary rows and one linked row. Moving the linked row across ranks exercises distinct local gradients and a synchronized second accumulation. The fixture checks all local outputs, the 95% ordinary and 5% linked objective, summed statistics, gradient fingerprints before clipping, post-update weights and moments, segment visits and vocabulary lease activity. Restoring the first update reproduces the second. Target selections are independently checked against a direct search over the CPU mask on each slice. This test intentionally incurs the reference lookup cost.

The production configuration still needs a separately measured accelerator comparison. Measure prefill, forward, recomputation, communication, the slowest rank and peak memory at matching width and data placement. A reduction in mask operations and dynamic index searches does not imply proportional wall-time savings. The job's scientific comparison requires the original training source.

## Replay with generated CPU inputs

From the experiment directory in the original environment, run the CPU launcher once for each reader. The default launcher uses a private temporary rendezvous and local loopback. It checks available memory, accepts no external data and ends its two ranks on interruption. Preserve the same PyTorch version and CPU arithmetic if comparing exact digests.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
for arm in F1 F2 H1 H2
do
  python -BS -m joint_ddp "$arm" | cmp - "joint_ddp/$arm.json"
done
python -BS -m joint_ddp.verify
python -BS -m unittest discover -s joint_ddp/tests
```

A verified receipt proves the recorded equality under this fixture. No training or evaluation dataset enters these checks.
