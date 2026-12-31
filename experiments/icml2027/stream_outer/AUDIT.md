# Generated replay and restart audit

Run the audit in a fresh CPU process from the repository root. It prints one sorted JSON object after all local checks pass. The program reads the pinned code and public synthetic [reference report](../stream_c4/work.json). Checkpoints use in-memory serialization and weights-only loading.

```sh
cd experiments/icml2027
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s stream_outer/tests -p test_audit.py -v
python -B -m stream_outer.audit > "$OUT/outer.json"
python -B -m stream_outer.audit > "$OUT/repeat.json"
cmp "$OUT/outer.json" "$OUT/repeat.json"
```

Set `OUT` to a fresh output directory first. The [original prototype](model.py) and its geometry guard stay unchanged. The script pins their SHA256 values and the cycle-four reference. It records its own digest and Torch versions.

Each of F1, F2, H1 and H2 uses both `cast` and `both` with the same 256-position generated rows, BF16 autocast without caching, 64-position segments and an unfused AdamW optimizer. The original cycle-four control continues uninterrupted.

- **2 → 2** keeps two segments per group for both ordinary rows. The private nested control and bypass each restart from their own first update.
- **4 → 2** starts with a shared ordinary cycle-four update in a single group. Both private readers reload that checkpoint into the two-group geometry. The second row scores 11 targets, eight across the group boundary and three at the end. The first segment has no targets. CE uses the sum of target weights as denominator. Grouping changes only between updates and always matches across readers within an update.

This yields 16 trajectories and 24 active comparisons. Each restart must reproduce the model, optimizer parameter groups, step counters and moments. Each active update must also agree byte for byte on all four forward statistics, CE, gradient norm, gradients before and after clipping, model tensors and AdamW buffers. Only the local pairs are the strict numerical test. `archive_match` reports how the ordinary controls compare with the earlier published CPU runs. Review any false value before reporting reproduction. The sparse step has no archived counterpart.

The direct and privately nested readers log segment checkpoint requests and actual body entries separately. An independent wrapper on the original reader counts the forward and backward segment entries. Non-reentrant replay can stop partway through a group. The nested reader must reproduce the original segment counts and operation totals. The bypass must keep the initial visits and ordinary backward replay and remove the outer visits.

The [cycle-four counter](../stream_c4/audit.py) counts two operations per multiply-add for observed ATen `mm` and `bmm` calls. The causal-bias constructor exclusion is private to the generated mixer instance. `matrix_saved` subtracts the bypass backward count from the matched control. The forward counts must agree. Dispatch counts can omit fused operations. These tiny results cannot establish device speed, memory fit, distributed restart, training quality or eligibility for a release.
