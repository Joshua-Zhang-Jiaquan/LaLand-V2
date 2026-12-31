# Independent check of the 65K training diagnostic

This replay covers only the [registered experiment](../suffix_history/DESIGN.md) at updates 8,954 and 10,882. Each step has its own hard-coded report, source and window commitments. It authenticates the proposed summary and calls the existing read-only material loader for the original 110 training histories and recorded neural scores. The verifier never loads model weights or admits another training step.

## Checks

- Reconstruct all 440 histories with [append-only postings](../suffix_verify/causal.py). Retain the four latest eligible matches. Extend their shared suffix one token at a time and count ties with exact rational weights. Each label enters the table after the prediction. Recompute the census, changes in the vote distribution and correct older successors.
- In a full crop the older region ends before index 49,152. A successor there can be within 16,384 positions of an early target. Check strict age separately for every target.
- Swap only the first 49,152 positions between adjacent same-domain partners. Both arms keep the same neural scores throughout the four cache conditions. The two base readers are native 16K and cued 65K. A difference between those two also changes the routing policy.
- Difference successive prefix log marginals of the two experts to recover conditional loss. Check against exclusive prior odds, recompute the fixed and static controls, and verify the episode regret bound.
- Resample whole reciprocal pairs with replacement within domains. Each of 10,000 draws includes 16 English, 7 Chinese, 16 math and 16 QA pairs, keeping all 55 pairs equally weighted. Draws at seed 42 are shared across readers and conditions. Verify all 384 estimates and pointwise intervals, their domain means, directional counts and leave-one-out sensitivity for each posterior length gain, and every decision. Floating estimates allow absolute error up to 1e-11.

The output includes descriptive pair counts in positive, negative and tied order. A positive length effect means lower loss with the 65K cache than with the 16K cache. A positive swap effect means higher loss under donation. A positive over-fixed effect favors sequential odds over fixed Q.

## Reproduction

From the repository root, use the original offline CPU environment. Supply the private experiment roots, the archive directory for each step with its adjacent JSON report, and the corresponding pinned summary.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m unittest discover -s experiments/icml2027/suffix_history_verify/tests
python -B -m historical_reader suffix_history_verify --root "$ROUND_FOUR" --pilot "$PILOT" \
  --step 8954 --folder "$SOURCE_65" --summary experiments/icml2027/suffix_history/f2-f1-8954.json
python -B -m historical_reader suffix_history_verify --root "$ROUND_FOUR" --pilot "$PILOT" \
  --step 10882 --folder "$SOURCE_65_LAST" --summary experiments/icml2027/suffix_history/f2-f1-10882.json
```

This check is conditional on the archived neural likelihoods and reused training histories. It does not establish benchmark generalization, free-generation performance or a deployment cost.
