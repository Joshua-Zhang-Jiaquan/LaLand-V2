# Planned targets and shared causal layouts for predictive students

The [adapter](__init__.py) combines [state_empty](../state_empty) with the two [stream_joint](../stream_joint) changes. It supports generated tiny P1, P2, D1 and D2 on CPU. It keeps the original frozen teacher, state reader, copy adjustment, FP32 group sums, segment checkpoint, BF16 table cast and empty-tile rule. No worker imports this package.

* [Target offsets](../target_offsets) come from the same CPU mask as the original inputs. A plain row reuses one local range. A linked row stores one ordered vector with segment bounds. The adapter checks the identity and versions of the row tensors. The indexed segment sees only its own views at the original selection point, after computing hidden states.
* The original cycle-four layout entry rejects teacher features. This adapter uses the state student's teacher and carry checks, then enables the [shared decoder](../decoder_layout) inside each segment. Each visit constructs the causal layout once for all decoder layers and joins two disjoint masks. Replay rebuilds that layout. A finally block restores the prior context even if replay stops early.

For the generated comparison use `state_joint.make(arm)` with `state_joint.inputs` and the tiny stream dimensions in `state_joint.audit.settings(arm)`. Forward and backward share one `state_joint.row_scope(net)`. The procedure uses 64 positions per segment and two segments per group. It requires the original detached teacher features, row seeds and uncached BF16 autocast.

## Paired CPU checks

From `experiments/icml2027` run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s state_joint/tests -v
python -B -m state_joint.audit
```

The [audit](audit.py) compares each student against its matching state_empty control on widths 256 then 288. Each update uses three ordinary rows and one linked row with 11 targets. Both paths reload model and AdamW state between updates. Checks cover ordered target views during forward and replay, input bytes, teacher basis, unchanged teacher targets, outputs, objective, statistics, gradients after each row, clipping, updated parameters and AdamW state. The second update exercises active clipping and a 32-position tail. The tests also cover a sparse D2 row without counters, swapped or mutated inputs and cleanup after interrupted replay.

Each student produced the following counts over its two updates.

| Observed work | state_empty | state_joint |
|---|---:|---:|
| Segment visits in forward + replay | 36 + 36 | 36 + 36 |
| Target nonzero calls in forward + replay | 36 + 36 | 0 + 0 |
| Shared layouts in forward + replay | 0 + 0 | 36 + 36 |
| Decoder score mask fills in forward + replay | 288 + 288 | 144 + 144 |
| Decoder gradient mask fills | 288 | 144 |
| Vocabulary table derivatives | 33 | 33 |

The counters observe eager CPU model calls after input preparation. Each linked row still requires a CPU index search. The audit independently checks every segment view against the dense loss weights. The combined mask requires storage, and a larger model may have different costs. The counts provide no estimate of CUDA throughput, host transfer overhead or peak memory.

Two fresh processes reproduced the [same counters](work.json) for each of the four arms. The harness checks all generated training tensors before emitting the counts. Run `python -B -m state_joint.audit | cmp - state_joint/work.json` in the environment above.

## Two-rank replay

The [two-rank Gloo adapter](distributed.py) validates dense row labels and
seeds before forwarding the same selected IDs and planned sparse targets.
We ran two passes for each student. All eight reports matched each other
within arm and matched the [native update fingerprints](distributed.json)
through clipping, AdamW and restart. This checks distributed training on
generated CPU examples. H100 activity, memory and speed remain unmeasured.

~~~sh
export GLOO_SOCKET_IFNAME=lo
for pass in first second
do
    mkdir "$pass" || exit 1
    for arm in P1 P2 D1 D2
    do
        python -B -m state_joint.distributed "$arm" > "$pass/$arm.json" || exit 1
    done
done
python -BS state_direct/collect.py --case state_joint --passes first second | cmp - state_joint/distributed.json
~~~
