# CPU cost at fixed sparse history, F2 step 11,394

[Design](DESIGN.md) · [Full CPU and elapsed times](TABLES.md) · [Measurements](trained-11394.json) · [Language comparison on different inputs](../read_cost_131/README.md)

**Shortening the neural input saved substantially more time at prefill than across the complete request.** For the change from D to A, process CPU time fell by a paired median of 49.0% at prefill, 45.9% through the first prediction and 6.1% through 64 predictions. The four total D/A ratios were all above one. Later predictions occupied most of the request. Removing the second query alone did not consistently reduce CPU time at either neural length.

| Path | Prompt positions seen by the neural reader | Queries per block | Median prefill | Median through first prediction | Median through 64 predictions |
|---|---:|---:|---:|---:|---:|
| A | 65,280 | 1 | 2.325 s | 2.625 s | 20.107 s |
| B | 65,280 | 2 | 2.283 s | 2.565 s | 19.753 s |
| C | 130,816 | 1 | 4.543 s | 4.813 s | 21.026 s |
| D | 130,816 | 2 | 4.588 s | 4.872 s | 21.411 s |

The same sparse index saw all 130,816 visible IDs. Paired median CPU time ratios D/A were 1.9613 at prefill, 1.8486 through the first prediction, and **1.0649** [range 1.0585 to 1.0782] for the full request. The last elapsed-time ratio was 1.0651 [1.0479 to 1.0772]. For each percentage we computed 100 times one minus A/D within each order, then took the median. A median of paired ratios can differ from the ratio of the medians.

The input is a generated repetition with an exact continuation over 65,536 positions away. All four paths used the same forced IDs, one thread, batch one, BF16 and the actual trained F2 weights. Greedy predictions are computed, then the next forced ID enters both histories. The implementation includes the slow reference decoder. This does not establish unforced generation quality, independent corpus performance, GPU throughput or scaling.

## Execution and validation

The first warmup exposed an incorrect one-query setting. The model's internal preparation reset an outer feedback flag. The call counter rejected that attempt before any measured requests. We corrected the adapter to supply an explicit per-call round count. The counter now observes query projections without changing them. A separate tiny F2 test compares all logits and pointer scores against a hook that forces the requested round count.

The complete run contains four warmups and 16 measured requests. During collection the host wrapper exited. The same CPU process continued writing to its original private output file. We waited for its exit and verified all 20 completion records, every repeated decision signature, the workload counts and the clock calculations before accepting the output. Neither the instrumented model nor the measured run was restarted mid-comparison. The CPU host was shared with other work.

## Reproduction

Use the historical environment from `experiments/icml2027`. The tests and table reconstruction need no trained weights. A new measurement requires an authorized copy of the original training checkpoint. Elapsed times will vary.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider read_time_131/tests
python -B -m read_time_131.table --sha256 10a56e32c12873bd3352c410c939f0e6f488f5bf7c8a413ef9a3121b471c0a86 \
  | cmp - read_time_131/TABLES.md
python -B -c 'from historical_reader import launch; import sys; launch(["-m","read_time_131.run",*sys.argv[1:]])' \
  --root "$ROUND_FOUR"
~~~

For a fresh CPU F2 network in evaluation mode, construct `read_time_131.Session(net, prefix, "A")` inside the same inference and precision scope as generation. The wrapper exposes `generate(count)` and `teacher_forced(ids)`, including both cursors and a strict 256-token budget per request. The original trainer and earlier 65K decoder remain unchanged.
