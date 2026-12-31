# Ordered vocabulary gradients on generated CPU students

**Chaining only the vocabulary derivatives changed the tied gradient.** Letting the input embeddings read the same FP32 identity chain restored byte equality in the tested tiny students. This is an opt-in CPU experiment with no trainer entry point.

## Why order matters

The [direct head](../projection_grad/candidate.py) casts each separate BF16 weight derivative into a fresh padded FP32 result. Autograd combines those results with the clean encoder and shifted decoder embedding gradients on the shared leaf. In the generated ordinary D2 example the backward order repeats one vocabulary contribution followed by two embedding contributions, five times. Summing the five vocabulary contributions first changes where rounding occurs.

The [isolated check](tests/test_link.py) supplies three successive contributions of 2²⁴, 1 and −2²⁴. The middle one is a tied embedding gradient. FP32 gives zero in the original order and one when the two vocabulary terms cancel first. In the [student probe](probe.py) the individual vocabulary products, embedding derivatives, outputs and all other parameter gradients match byte for byte. Folding the observed contributions in their actual order reconstructs the direct gradient. Grouping the vocabulary contributions at the earliest forward projection reconstructs the differing CE-only result.

## Implementation

Use `state_chain.make("D2")`, [state_joint.inputs](../state_joint) and `with state_chain.row_scope(net)` around one generated row's forward and backward. Only the explicit diagnostic `order="ce_only"` leaves the embeddings outside the chain.

Each nonempty 256-target CE tile receives a new [autograd link](link.py). Its outputs are an identity view of the master and a distinct gradient path on the row's single detached BF16 payload. Later embeddings consume the identity view. A backward call allocates a fresh full FP32 result. If a later contribution exists, the call combines its active prefix with this tile's BF16 derivative using `torch.add(..., out=...)` and copies the padding. Otherwise it casts the prefix and clears the padding. The inputs remain unchanged. Forward views intentionally share storage. No backward result shares storage with its inputs.

Empty cuts retain the [existing rule](../state_empty). They create no link, but their embeddings still contribute, including on the mask-token row beyond the active vocabulary. Checkpoint recomputation uses the original direct edge to rebuild saved tensors without appending to the forward chain. The parameter registry, teacher, hidden-state arithmetic and loss reductions remain unchanged.

## Measured work on two generated D2 rows

The [observations](observed.json) are single-thread eager CPU counts with 288 positions, five cuts, a 100 × 16 table and 96 active rows. Copy bytes count explicit BF16-to-FP32 prefix copy destinations. Full additions count eager FP32 table-shaped add operations during backward.

| Row | Path | Prefix copy bytes | Mixed prefix adds | Full additions | Fresh FP32 result bytes | Changed table coordinates |
|---|---|---:|---:|---:|---:|---:|
| Ordinary | Direct | 30,720 | 0 | 14 | 32,000 | Reference |
| Ordinary | CE only | 6,144 | 4 | 10 | 32,000 | 3 |
| Ordinary | Tied | 6,144 | 4 | 10 | 32,000 | 0 |
| Linked | Direct | 18,432 | 0 | 12 | 19,200 | Reference |
| Linked | CE only | 6,144 | 2 | 10 | 19,200 | 1 |
| Linked | Tied | 6,144 | 2 | 10 | 19,200 | 0 |

The largest absolute CE-only discrepancies were 7.45 × 10⁻⁹ and 9.31 × 10⁻¹⁰. The tied version replaced four ordinary and two linked copy-plus-add pairs with mixed additions. Each combined result still writes the prefix and copies its padding. Backend promotion may introduce internal temporaries. The identity dependency can serialize work and affect gradient readiness. These counts establish neither peak memory nor speed.

## Reproduce

From `experiments/icml2027` run

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s state_chain/tests -v
python -B -m state_chain.probe | cmp - state_chain/observed.json
```

The [paired tests](tests/test_student.py) compare P1, P2, D1 and D2 on two generated updates with a strict in-memory model and AdamW reload between widths 256 and 288. They check registration, teacher features, checkpoint replay, per-row accumulated gradients, clipping, updated weights and moments. A separate D2 control uses [512-position cuts](../state_tile/probe.py) to span multiple 256-target projections. Another moves sparse answers ahead of two empty trailing cuts.

The code is first-order only. A standalone negative-zero padding value retains its sign on copy, whereas adding a padded positive zero can clear it. That artificial difference is explicitly tested. No padding difference appeared in the generated student comparisons. The original row lease observes one master-gradient hook, but this does not verify distributed reducer order, other autograd schedules, CUDA kernels, larger dimensions or long-run optimizer equivalence.
