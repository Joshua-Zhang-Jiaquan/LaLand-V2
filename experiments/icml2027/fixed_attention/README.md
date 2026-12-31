# Isolating attention rounding in the incremental F2 decoder

Use the same evaluated CPU model, 130,816-ID prefix, treatment and forced continuation for each reader. These controls vary the grouped attention axes **after RoPE and before the output projection**. The 48 history columns, causal slot, rotary positions, linear state, background mass and adjusted visible count stay fixed. The mask admits only valid history and real local keys through the current slot. No future ID enters the decoder.

| Session | Query slots per head | Key columns | Score entries per head per complete block |
|---|---:|---:|---:|
| `read_incremental.Session` | 1 | 49–80 | 2,064 |
| `fixed_attention.KeyWidth` | 1 | 80 | 2,560 |
| `fixed_attention.QueryRows` | 32 | 49–80 | 66,048 |
| `fixed_attention.Session` | 32 | 80 | 81,920 |

All four use 32 QKV, output and FFN positions per layer per generated block. Standard `read_time_131.Session` uses 1,024 positions and 81,920 score entries per head. The table assumes an aligned start and one prediction per decision. Extra query rows also repeat linear-state products. The controls inherit the incremental work meter, whose decoder position count describes the projections. It excludes padded attention work and temporary tensors. These are numerical controls with no timing claim.

Padding fills zero rows at unused query slots or zero columns to the right of real keys and values. Causal masks exclude those columns from active rows. Only real outputs, keys and values propagate. The query count inside the upstream residual reader remains independently set by A–D. Prefill, pointer, overlay and clean commits all use the original methods.

## Optional untimed trace

```python
from fixed_attention import Session
from fixed_attention.trace import trace, first_change

s = Session(net, prefix_ids, "D")
with trace(net, s) as entries:
    steps = list(s.teacher_forced(observed_ids))
differences = [first_change(a, b) for a, b in zip(reference, entries, strict=True)]
```

Build `reference` the same way with `read_time_131.Session`. Use one session at a time, after prefill and before any peek. Each ordered dictionary holds eight SHA-256 hex digests per layer. The order is `body.0.qkv.input`, `body.0.qkv.output`, then the corresponding input and output of `out`, `gate_up` and `down`, followed by the next layer. Each hash includes the ASCII prefix `dtype|numel|` and contiguous native bytes of the current row only. Slot selection uses the neural position and aligns native 32-row projections against active incremental outputs. No tensors or IDs remain in the trace. Keep per-position records local and publish aggregates only.

`first_change` returns the earliest unequal boundary or `None`. Equal QKV outputs and changed `out.input` locate the difference between those measurements. This includes rotation, attention and the effect of earlier cached keys and values. Compare earlier slots too. Equal projection inputs and changed outputs implicate that projection's arithmetic. Matching fingerprints leave final normalization, vocabulary and pointer computations outside the check. An unequal hash conveys neither magnitude nor prediction quality.

## Generated checks

The isolated test holds the actual projected QKV fixed for one tiny native block. For the variable, fixed-key, fixed-row and combined shapes respectively, FP32 inputs to the output projection changed on 32, 32, 5 and 0 of 32 slots. Maximum absolute differences were 1.86e-8, 2.24e-8, 1.30e-8 and zero. BF16 rounded all four to the same outputs on this host. In a separate tiny two-block D run, every BF16 path matched its native decisions and logits. FP32 logits still differed by up to 7.46e-9 with both axes restored. This leaves other sources of rounding possible and does not establish trained agreement.

Run from `experiments/icml2027` with project dependencies installed.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s fixed_attention/tests -v
python -B -m fixed_attention.tests.test_controls
```
