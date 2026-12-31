# Frozen state-loop language comparison

This development diagnostic uses one preregistered P1, P2, D1 or D2 checkpoint at
a time. It leaves training, qualification and native development scores unchanged.
It measures sensitivity to Gaussian initialization when the visible prefix changes.

## Inputs

Run from `experiments/icml2027` using externally reviewed binary and training
release hashes. Use the source revision matching the training receipt.

~~~bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m state_score --checkpoint "$FILE" --sha256 "$CHECKPOINT_SHA" \
  --release-sha256 "$RELEASE_SHA" --data "$PILOT" --arm D2 --step 128
~~~

`--feedback` adds the two [within-checkpoint interventions](../state_intervention/README.md).
The command prints aggregate JSON only. It never launches jobs, writes records,
loads a teacher or opens training tokens. The data root supplies release metadata,
the authenticated development panel, its two supplements and tokenizer. Stage the
supplements through the existing reviewed process beforehand.

The loader reconstructs the registered recipe at its 10B horizon. Checkpoint
metadata stores the fixed recipe without the requested stop. The actual step,
schedule positions, packet prefix and Adam counters are independently checked.
The step must be at least 120. Step 120 is a qualification checkpoint. Ordinary
saves such as 128 and the short tail at 8,834 are valid. Use explicit witness
hashes, never values inferred solely from the file being checked. This is an
inference loader. It checks Adam moment shape and dtype. Training restart,
numerical checks on the moments, budget and admission require their existing audits.

## Paired design

Score the same final 256 targets after cropping each registered 16,384-token
window to its last 4,096 tokens or keeping it intact. Use the exact state-loop
panel order, 58 documents in each of English, Chinese, mathematics and QA.
Compute both deployed and pointer-disabled token NLLs from each identical
decoder output. Within one visible width verify identical memory contents,
selected pages, prefix copy features and pointer bias for every branch.
Use CPU FP32 and batches of two. Native means the original inference path in
this precision. GPU BF16 results may differ.

| Noise policy | Full seed | Short seed | Purpose |
|---|---|---|---|
| native | implicit 42 | implicit 42 | Original offset-dependent scorer |
| anchored | implicit 42 | shifted 42 | Change only the short crop's draw to the existing full draw |
| document | 43 + zero-based panel ordinal | shifted full seed | Independent sensitivity to a second fixed assignment across documents |

The stateless generator addresses each suffix coordinate by
`(prefix_tokens × latent_width + seed × 0x1E35A7BD + coordinate) mod 2^32`.
Shifting the seed adds the omitted counter distance using the odd multiplier's
modular inverse. Verify equality against the actual Gaussian implementation.
The assignment never uses token IDs or labels. The model receives its original
crop-specific rotations, offsets, prefixes and lookup indices. P arms have no
noise and must give identical losses under all policies.

Positive `context` means lower NLL at 16K. Positive `pointer` means lower NLL
with copying enabled. Sensitivity measures each aligned context effect minus
the native effect. When requested, feedback is skip-only minus native, skip is
reset minus skip-only and total is reset minus native. Positive values favor
keeping that path. One-step interventions must be exactly null. For contrasts
of context effects, the sign follows the same subtraction order as for NLL.
For instance, `pointer.context` is the pointer-disabled 4K–16K gain minus the
deployed 4K–16K gain. The per-document token reductions here use FP64, so
rounding can differ slightly from a stored FP32 row mean.

Use equal-weight document means, paired contrasts and 10,000 stratified whole
document percentile draws at seed 42, sharing draws across all conditions.
Intervals describe this development sample conditional on the fixed draw
assignment and checkpoint. They exclude training seed uncertainty and are
unadjusted for multiple comparisons. No estimate establishes effectiveness
beyond 16K, free generation quality, or a change in training efficiency.


## Reproduction

Run `python -B -m unittest discover -s state_score/tests` with the environment
above. Tests use generated tiny models and fabricated receipts and check native
parity, feedback controls, future-label isolation, exact latent draw matching,
independent draw arithmetic, threshold cases and the command's aggregate schema.
