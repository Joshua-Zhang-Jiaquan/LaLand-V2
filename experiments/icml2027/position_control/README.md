# Can the overlap reader follow a displaced value?

[Fixed design](DESIGN.md) · [Aggregates](evidence.json) · [Interpretation](../../../results/icml2027/screens/POSITION.md)

This is a paired placement diagnostic on a reused training packet. The model here is the small frozen ID reader, including its choice of one or two historical pages. There is no neural decoder, autoregressive rollout, or second archive search. View 0 is checked against the earlier [lookup experiment](../signature_gate/README.md) at every reported cut.

### How to verify

From `experiments/icml2027` with the Python standard library alone, run

```sh
python -S -m position_control.review
```

This checks the frozen design, measured source, earlier release, per-task and first-query margins, paired transitions, population nesting and the primary calculation. The aggregates can establish count consistency. Only a replay on the training packet can check the address tensors and the membership of each witness.

### Owner replay

Use the same environment, original protected selector and two separately reproduced training fits as [the preceding study](../signature_gate/README.md). Use absolute paths. `OUT` is a private, empty, owner-only directory outside the repository and data tree. Set `DATA` to the approved training root. `SEL`, `FIT_A` and `FIT_B` point to the protected selector and two independent frozen fits, respectively.

```sh
set -eu
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
PIN=346a4e1565fe008b8e8e9b69003c27df4bc74a953d23f3a3393c2731c8291f88
test "$(python -m position_control.worker --identity)" = "$PIN"
for k in a b
do
  python -m position_control.worker --expected "$PIN" --data "$DATA" \
    --selector "$SEL" --first "$FIT_A" --second "$FIT_B" \
    --out "$OUT/position-control-$k.json"
done
cmp "$OUT/position-control-a.json" "$OUT/position-control-b.json"
cmp "$OUT/position-control-a.json" position_control/evidence.json
python -m pytest --import-mode=importlib -q position_control/tests
```

The [transform](views.py) consults only the retrieved tokens, visible query and historical positions. [Prediction](measure.py) checks both decisions and the full address tensor before consulting the target, then [a scalar witness](witness.py) independently checks the target displacement. The [counter](counts.py) retains only aggregate margins, paired counts and the number of packed rows. No target or ID pair is published.

### Reading the counts

* `target_hit` checks scored tokens only. A short answer can match despite reader abstention on a later padding slot. `complete` requires all four proposals. `complete_hit` requires both conditions.
* `affine` and `lookup` count decisions to accept a complete proposal. Their `_hit` and `_wrong` counts partition those decisions. The denominator of the primary contrast includes abstentions and errors.
* `all` includes every question. `two` and `four` impose the displacement requirements independently of top predictions or gate decisions. The latter is nested in the former. Only these subsets test the unique-address bound.
* `contrast` always compares +1 with 0. A win changes the named indicator from false to true. `scored_top_changed` checks only scored IDs and `top_ids_changed` includes every slot. `success_counts` uses all views of its subset.
* `first` is one query per packed row before eligibility filtering. It overlaps the task counts. A row may contribute to multiple tasks.
