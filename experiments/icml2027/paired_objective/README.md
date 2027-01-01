# Can the training signal distinguish four remote edits?

**Prospective CPU prototype.** Use this as an ablation of supervision, independently of the choice of reader. No campaign run imports these files. The [current comparison](../cycle_four/README.md) changes what the second query reads. The [fixed-condition proposal](../state_loop/README.md) changes the state transition. Neither comparison contains this loss.

The [remote arithmetic design](../sums_262/DESIGN.md) illustrates the problem. An exact lookup can expose both operands while the generated answer still fails. The [assignment analysis](../answer_assignment/DESIGN.md) scores how a reader distinguishes alternative answers to matched edits. This prototype tests whether an inexpensive differentiable signal can target that distinction during training. No prompts, labels or task templates from that evaluation are eligible training inputs.

## Intervention

Form four **training-only** histories with two independent remote edits in a crossed design. Keep the rest of the visible prefix identical, including the question, offsets, masks, resets and common beginning of the answer. At the first token where answers diverge, all four target IDs must be distinct. Use a causal next-token model. The reader must have finished its forward pass before the scorer uses the set of answer IDs. Do not pass candidate IDs, row labels, page hints, a permutation index or the other prompts into the reader. Keep per-example masks and any feature noise independent of the labels. Randomize row assignment and the relation between edits and target IDs across families to avoid predictable position or vocabulary shortcuts.

The [layout check](layout.py) requires exactly two one-token differences before that position and checks both crossed axes. At 524K require more than 262,144 intervening tokens after **each** edit. Shorter widths require an explicitly chosen shorter separation. The check cannot verify the truth of a label, the absence of alternate clues, a tokenizer, the data split, or that the model obeys causality. It assumes a single uninterrupted causal stream. It does not license a training release.

Let $S_{ij}$ be the model log probability of answer token $j$ after prompt $i$. Choose the same column order as the four rows, so the correct assignment is the diagonal. Use the following unnormalized loss once per quartet.

$$
L = \log \sum_{\pi\in S_4}
\exp\Big(\sum_{i=1}^4 (S_{i,\pi(i)}-S_{ii})\Big).
$$

This conditions the model's four independent categorical draws on using every candidate exactly once. It is a conditional predictive objective. Preserve the original language and linked-answer cross entropy, including each of the four target tokens. Each row or column offset occurs once in every permutation and cancels. The score derivative is the posterior probability of matching row $i$ to column $j$ minus the indicator for $i=j$. Every row sum and column sum of the gradient is zero. A global popularity bias shared by all four rows receives no assignment gradient. A model can have an excellent assignment score while assigning negligible absolute probability to all four answers.

### What the auxiliary objective can miss

* Four identical score rows imply loss $\log 24$. If the scores also have identical Jacobians the parameter gradient from this term vanishes. The usual token loss is still necessary.
* If a reader sees just one edit axis, it cannot distinguish the two rows at each level of that axis. At least four assignments have the same score as the diagonal, so loss is at least $\log 4$ under that restriction.
* Independent evidence for each axis can drive loss toward zero. A matching score alone cannot demonstrate joint reasoning. Measure the actual answers under single-axis swaps, both swaps, unrelated changes, a shorter crop and erasure of the remote distinctions.
* Restricting each background to one use reduces independent data. Repeating a prefix four times also changes its training weight. Compare against the same matched rows without the auxiliary term, and against the existing diverse rows, at equal physical positions and matched training time. Count one family per resampling unit.

## Cost and numerical constraints

[Four-column scorer](scores.py) · [Assignment and gradient adapter](loss.py) · [Generated checks](tests)

For a selected position, reuse the original vocabulary logits $v$, the unweighted vocabulary CE $c$ at the true token $y$, and the original copy head. Recover $\log Z=c+v_y$ **with gradients**. If the vocabulary probability has weight $k$ and the copy probability has weight $u$, let $p_j$ be the total pointer probability at every valid address containing candidate $j$. The following four scores differ from the log mixture probabilities by one row constant.

$$
S'_j=\log\left(\exp(v_j)+\frac{u}{k} Z p_j\right).
$$

When no candidate has a valid pointer address, the four logits alone suffice. Otherwise the correction must include every duplicate, even when only the wrong answer is present. Never select which training examples to keep by inspecting the reader's addresses. The reference checks the offsets and mixture arithmetic against the actual [copy head](../architecture/copy_read.py). The caller must supply the pre-pointer CE and its matching logits from the same graph. No new vocabulary projection is required in the algebra. The existing trainer has no such tap yet. A fused or streamed implementation needs separate hardware checks.

With 16 rows per eight-rank update, place the four linked examples on distinct ranks in the same microstep, for example the second. The other 12 rows remain ordinary. The caller must check placement explicitly. A detached all-gather of four FP32 values per rank yields 128 bytes of scores per rank, excluding communication protocol and synchronization. Each owner restores **only its own live row** in the common matrix. Each other rank keeps a zero gradient connection to its graph. Multiply each local derivative by eight before one standard DDP average. Summing these eight partial derivatives gives the serial derivative. Never use a second world-size multiplier from the main objective. Report the unscaled value once. Keep collectives outside checkpointed functions.

For a first small-weight control, set the coefficient of one quartet to the same scalar used for **one** linked token in the registered objective for that global batch. Freeze the number of quartets and the total label count in advance. The generated check below uses one quartet, four linked labels and 12 plain targets, with coefficient 0.05/4. No model configuration or training weight has been changed.

## Distributed CPU check

The [eight-process check](gloo.py) uses a generated linear model in FP64 with a vocabulary and copy distribution. Each rank accumulates one ordinary microstep under `no_sync()` and one synchronized microstep. The second contains four linked rows on distinct ranks. A reference implementation evaluates the full mixture and the 24 permutations on all 16 rows together. Both take two AdamW steps, changing the owners for the second step. The first quartet has distinct inputs. The second gives every owner exactly the same input with different target labels, removing all useful matching information.

| Generated control | Assignment loss | Largest reference auxiliary gradient | Largest total gradient discrepancy | Largest parameter discrepancy |
|---|---:|---:|---:|---:|
| Distinct inputs | 4.42742938 | 2.19016 | 9.03 × 10⁻¹⁷ or less | 1.74 × 10⁻¹⁸ or less |
| Same input | 3.17805383 | 2.41 × 10⁻¹⁶ | 8.33 × 10⁻¹⁷ or less | 1.39 × 10⁻¹⁷ or less |

The same-input loss equals log(24) and its auxiliary gradient is zero to roundoff. The maximum absolute error across all quantities was below the preset tolerance of 10⁻¹¹. [Two independent runs produced identical JSON](generated.json). These checks verify the gradient accounting for a small generated model. They cannot establish hardware speed, BF16 accuracy or a gain in language modeling. The [known-set matching results](../answer_assignment/README.md) leave little room on that metric, so this is a secondary ablation. The main target is accurate multi-token generation with no candidate set.

Run from `experiments/icml2027` with the versions used for [CPU checks](../README.md). The generated file records the exact Torch build. Exact-byte comparison applies to that environment. The numerical checks also run before writing the report.

```bash
set -eu
export GLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -W error -m unittest discover -s paired_objective/tests
out=$(mktemp -d)
python -B -m paired_objective.gloo --output "$out/report.json"
cmp "$out/report.json" paired_objective/generated.json
```

## Evidence needed before use

1. Reproduce the CPU loss and gradients, including duplicate pointer entries, invalid padding, detached or stale rows, row and column shifts, and erasure of both edits.
2. Build an independently checked training-only release with separate backgrounds, keys, operators and templates from development and held-out tasks. Keep teacher inputs, corruption, row seeds and all denominators identical across the loss comparison. Demonstrate no target leakage by editing the answer and future suffix with a fixed prefix and comparing the actual tap.
3. Qualify the full implementation at matched rank placement, mixed precision, gradient accumulation, restart, memory and time. The CPU implementation performs synchronous validity checks. The all-gather can introduce a new wait even though the tensor is small.
4. Decide usefulness by unconstrained causal likelihood and greedy answers, including controls that require new transformations. Check language loss per domain and on continuous same-source targets with and without genuinely remote history. Keep the existing [evidence requirements](../../../LONG_GOAL.md#advancement-and-claim-rules) and the single-seed development limit.
