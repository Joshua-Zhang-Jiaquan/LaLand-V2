# Keep cycle-four group sums and remove only outer replay

This opt-in local study compares two ways to run the same streamed AR row. The control uses nested checkpointing. The candidate calls the original group body directly and checkpoints every segment. Neither treatment changes the two levels of additions, the chronological carry, the lexical lookup, the local mixer, the aligned head or the chosen reader.

[model.py](model.py) uses the [cycle-four factory](../stream_c4/__init__.py) and a private binding of [Model.forward](../architecture/network.py). Its single replacement for `stream_checkpoint` recognizes the nested group by code object and private binding. All other calls must target the expected bound segment method. The other model functions keep their original globals. A fresh row scope must enclose one forward and its complete backward. There is no trainer, release or scheduler integration.

Use `from stream_outer.model import make, observe, row_scope`. Construct each comparison with the same arm, mode and state dictionary. Pass `bypass=False` for the nested control or `bypass=True` for the candidate. F1 and H1 use one read. F2 and H2 keep the cycle-four residual read. Both modes reuse the BF16 table cast. Mode `cast` keeps internal checkpoints. Mode `both` retains activations inside each checkpointed segment, exactly as in the corresponding cycle-four control.

## Generated CPU checks

Run from the repository root in a compatible local environment.

```sh
cd experiments/icml2027
python -BS -m unittest discover -s stream_outer/tests -p test_geometry.py -v
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s stream_outer/tests -v
```

The tiny tests compare the original cycle-four implementation, the private nested control and the bypass on generated 256-position rows. They require byte equality of all forward statistics, normalized CE and every named gradient. A 288-position sparse row stresses empty target segments, an uneven CE tile, a partial final segment and a singleton final group. Optional `with observe(net) as events, row_scope(net) as lease` records group and segment entry offsets for tiny rows only. `registered` and `rebuilt` count checkpoint requests. `forward`, `nested` and `backward` record original segment entries, extra visits inside group replay and ordinary segment recomputation. Early stop can interrupt the final checkpoint request of a group before its body runs.

A separate rounding control feeds the original forward reduction FP32 segment losses of 16,777,216 followed by three ones. Summing in two original groups gives 16,777,218. Folding four terms into one group gives 16,777,216. Increasing group width to suppress replay would confound this comparison.

## Arithmetic at 200M

At 65,536 positions the native forward already skips outer checkpointing. The prototype accepts only the longer [cycle-four geometries](../stream_geometry/README.md) at this scale, with 4,096 positions per segment, 16 segments per group and 256 targets per CE tile.

| Positions | Direct segment visits | Full nested scenario | Nested boundary MiB | Direct boundary MiB |
|---:|---:|---:|---:|---:|
| 131,072 | 64 | 96 | 38 | 346 |
| 262,144 | 128 | 192 | 146 | 762 |
| 524,288 | 256 | 384 | 426 | 1,658 |

Visit scenarios assume one original forward and one inner checkpoint replay. The full nested scenario adds a complete extra pass. Boundary sizes include only distinct BF16 K/V chunks and posting snapshots at retained forward inputs. Raw IDs, other states, temporary tensors, logits, backward work and allocator overhead remain outside these totals. The figures are arithmetic. Actual replay counts, peak memory, update time, distributed synchronization and optimizer parity need independent measurement before considering adoption. No model quality, hardware feasibility or speed claim follows from the tiny checks.
