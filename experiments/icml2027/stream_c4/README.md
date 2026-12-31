# Can the 65K reader spend memory to avoid recomputation?

The [registered local study](DESIGN.md) compares four exact implementations using generated inputs. It covers all four current readers. Together, retaining activations within each checkpointed segment and sharing a detached BF16 vocabulary copy per row reduced counted matrix arithmetic by **12.73–14.87%** in this small CPU experiment. A hardware trial is necessary to learn how this affects GPU memory, speed or stability. The live training release is unchanged.

## Operators and gradients

The [accounting replay](work.json) uses two 256-position rows of generated text, 64-position segments, the unmodified tiny presets and one CPU thread. Each row has a separate optimizer step. The second starts from serialized parameters and optimizer states. All four variants and both group sizes gave byte-identical initial tensors, outputs, trainable gradients, parameters and optimizer states at both steps. All numbers below are from update one. Outer checkpoint replay is inactive at group 4 and active at group 2.

| Reader | Group | Original matrix work | Combined change | Reduction |
|---|---:|---:|---:|---:|
| F1 | 4 | 191,315,968 | 162,873,344 | 14.87% |
| F2 | 4 | 195,887,104 | 167,444,480 | 14.52% |
| H1 | 4 | 177,061,888 | 151,470,080 | 14.45% |
| H2 | 4 | 181,633,024 | 156,041,216 | 14.09% |
| F1 | 2 | 211,564,544 | 183,121,920 | 13.44% |
| F2 | 2 | 216,707,072 | 188,264,448 | 13.12% |
| H1 | 2 | 195,885,056 | 170,293,248 | 13.06% |
| H2 | 2 | 201,027,584 | 175,435,776 | 12.73% |

The counter includes ATen `mm` and `bmm` in forward and backward at two FLOPs per multiply-accumulate. It omits other work including attention kernels and optimizer arithmetic. The projection counter matches the shape of the transposed vocabulary table. Log-softmax counts include other heads. The trace excludes construction of the PyTorch causal mask descriptor, which is incompatible with this dispatch mode. The tests also check the uninstrumented operation.

For F2 at group 4 the forward arithmetic stays at 41,639,936. Backward arithmetic falls from 154,247,168 to 125,804,544 with retention. Native vocabulary conversions numbered 4 in forward and 8 during backward. Retention alone left 4 and 4. Sharing a BF16 payload alone or in combination left 1 and 0 while preserving independent FP32 gradient edges. The small vocabulary here understates the potential device traffic of repeated conversions.

## Distributed checks

The [two-rank Gloo test](distributed.json) uses the registered fixed DDP wrapper and optimizer grouping, 64 MiB buckets, gradient views, a 3-to-1 plain/linked mix, 11 answer tokens, 320 positions per row, 96-position segments and a deliberately uneven CE tile of 13. Each worker processes two different rows and delays synchronization until the second. Across 16 matched update pairs, rank gradients differed before synchronization, then agreed. Native and combined implementations matched byte for byte on all outputs, gradients before and after clipping, parameters and AdamW state. The candidate restarted between updates and the control continued. The reducer warned that its unused-parameter scan found no unused parameters in this fixture. The registered policy was preserved. All CPU evidence files reproduced byte for byte in independent processes.

The prefix tests mutate future tokens at segment cuts and inside blocks. They require unchanged addresses, earlier copy-adjusted distributions and earlier-only CE gradients, and cover every arm and implementation. The numerical probes use tiny generated fixtures, CPU BF16 autocast and an unfused optimizer. They cannot verify CUDA accumulation, peak activation storage, speed or full-scale DDP recovery.

## Local reproduction

From `experiments/icml2027`, include this directory, `../hl-block200` and the repository root on `PYTHONPATH`. Use the matching Torch environment and a new output path for the distributed report.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider stream_c4/tests
python -B -m stream_c4.audit > "$OUT/work.json"
python -B -m stream_c4.distributed --out "$OUT/distributed.json"
cmp stream_c4/work.json "$OUT/work.json"
cmp stream_c4/distributed.json "$OUT/distributed.json"
```

## Decision

First qualify cast reuse in isolation. Then test the combination at the same 4,096 × 16 geometry with the original CE chunk, DDP policy, weights, rows and denominator. One extra resident FP32 vocabulary plane at full size is already 3.79 GiB. Measure continuous per-board samples, update clocks, peak reservations, forward and backward parity, and actual synchronization. Require a reviewed hardware replay before adopting any change. Group replay first appears at 131K. A separate [geometry study](../stream_geometry/README.md) addresses the cost of preserving those group boundaries.
