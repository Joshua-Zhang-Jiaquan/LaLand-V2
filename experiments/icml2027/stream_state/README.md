# Streamed predictive state update checks

This optional CPU prototype compares `native`, `cast`, `retain` and `both` on P1, P2, D1 and D2. A private binding changes only the aligned model class used by the [state constructor](../state_loop/model.py). All arms install the original StateReader with a fixed prefix condition, the same teacher projection and one autoregressive decode. No trainer or release imports this package.

For a generated stream use `net = stream_state.make("D2", "cast")`. The default size is tiny. Wrap **one complete forward and backward** in `with stream_state.row_scope(net) as counts`, inside the caller's synchronization context. Use uncached BF16 autocast for the forward, checkpointing enabled and no packed policy. Supply the detached teacher features and original per-row seeds. Exit before changing parameters. The two cast modes require this scope for reuse. Check `counts.casts == counts.backward == 1` after the scope.

* [Cast reuse](../stream_cast/candidate.py) holds a detached BF16 vocabulary per row. Each CE tile gets a fresh differentiable weight slice for separate FP32 gradient accumulation.
* [Retention](../stream_c4/__init__.py) removes inner layer and CE checkpoints under the existing segment checkpoint, with one row and at most 4,096 tokens per segment. Group checkpoints, segment order and grouped summation are unchanged.

## Generated checks

Run from `experiments/icml2027` with one CPU thread.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s stream_state/tests
```

The [trajectory test](tests/test_state.py) extracts fixed features from a frozen, randomly initialized tiny teacher. Each update has three plain rows and one linked row with 11 answer tokens. It uses the student recipe's denominators, 0.01 auxiliary weight, warmup learning rates and unfused AdamW. Width 64 with 32-token segments fits in one group of two. Width 160 with 64-token segments adds outer replay and a partial final group. Concentrated targets force norm clipping on update two.

The native model continues uninterrupted. Each candidate resumes from an in-memory weights and optimizer round trip. Tests require byte equality of initialization, teacher basis, row statistics, auxiliary loss, combined objective, gradients before and after clipping, updated parameters and AdamW state. Changing teacher targets must affect auxiliary loss while leaving the predictive outputs unchanged. Evaluation works without teacher features. Failure checks cover missing targets, packed calls inside the row scope, interrupted backward, weight mutation and oversized retention.

## Tiny CPU work counts

Separate dense 320-position probes use two segments per group. P2 exercises multiple CE tiles inside a segment. D2 exercises nested group replay. Counts include backward recomputation. Forward and backward casts count full conversions of the active tied table.

| Reader | Segment | Native casts | Retain casts | Cast or both | Native or cast matrix FLOPs | Retain or both matrix FLOPs |
|---|---:|---:|---:|---:|---:|---:|
| P2 | 288 | 3 + 6 | 3 + 3 | 1 + 0 | 241,602,944 | 206,049,664 |
| D2 | 96 | 4 + 10 | 4 + 6 | 1 + 0 | 272,394,112 | 236,840,832 |

The [counter](../stream_c4/audit.py) counts ATen mm and bmm at two FLOPs per multiply-accumulate. It omits fused kernels, optimizer operations and teacher generation. These implementation-sensitive counts describe two different geometries. They do not measure GPU performance.

## Memory limits

At development size a 248,070 × 256 BF16 table occupies 121.13 MiB. A single FP32 plane of 4,096 × 248,070 CE entries would occupy 3.79 GiB. The 640-wide teacher features alone occupy 80 MiB per 65,536-token BF16 row and 640 MiB per 524,288-token BF16 row. FP32 doubles those target sizes. These are tensor dimensions. Actual peak usage depends on checkpoint replay, activation lifetimes, allocator behavior and concurrent work.

For any future qualification, measure cast reuse first. Check the maximum per-rank allocated and reserved memory before retaining activations at each width. Include teacher execution, numerical parity, DDP accumulation, optimizer recovery and synchronized update time. The two-rank CPU check below covers DDP accumulation and restart on tiny models. Full-size GPU validation remains open.

## Two-rank training replay

[Checked summaries](distributed.json) · [Local test](distributed.py) · [Independent consistency checks](review.py)

On two CPU ranks the native, cast, retain and combined paths matched for P1, P2, D1 and D2. The test covered 32 consecutive optimizer updates across the 16 combinations. Another 16 updates repeated step two after restoring each implementation's own checkpoint. Twelve more repeated it after loading the native checkpoint into each alternative. All 60 updates used four generated rows apiece. A second complete run gave identical summary bytes. These are arithmetic checks. They give no estimate of training throughput or generalization.

The model used PyTorch BF16 CPU autocast with a frozen FP32 tiny teacher. Four rows of 256 or 288 tokens were split across two Gloo ranks. Only one rank had a linked row with 11 labels, and that role moved between steps. The three plain rows, linked labels and teacher losses contributed with coefficients 0.95 / (3 × width), 0.05 / 11 and 0.01 / 4. The trainer multiplied the local objective by two before DDP averaging. Each rank accumulated one unsynchronized backward and synchronized the second. The first local gradients differed, the final gradients agreed, and the second update exercised active clipping at norm one.

The comparison covered CPU row losses and auxiliary losses, normalization, rank reductions, unclipped gradients, clipped gradients, parameters, model buffers and AdamW moments. It used 64-token segments with groups of two. The source uses the original DDP unused-parameter check. PyTorch warned that all parameters were used in this fixture. This test cannot rule out conditional activity for other training inputs.

Reproduce from the experiment directory with the environment above. Each command starts two local CPU processes with a temporary file rendezvous. The report checker skips Gloo connection lines before the JSON record.

~~~sh
mkdir first second
for pass in first second
do
    for arm in P1 P2 D1 D2
    do
        python -B -m stream_state.distributed "$arm" > "$pass/$arm.json" || exit 1
    done
done
python -BS stream_state/review.py --passes first second | cmp - stream_state/distributed.json
python -BS stream_state/review.py | cmp - stream_state/distributed.json
~~~

The distributed test uses the model code from commit `4701a88` plus the test driver in this directory. A matching PyTorch build and CPU math path are needed for exact floating-point replay. The portable check validates arithmetic and fingerprint relationships in the report. It cannot regenerate parameter or gradient bytes without running the two processes.
