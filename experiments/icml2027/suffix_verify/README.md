# Independent verification of the lexical continuation analysis

This checker uses the authenticated archive restorer from [suffix_transfer](../suffix_transfer/DESIGN.md) for F1 and F2 at step 8,834. It pins the proposed summary and source digests. The only inputs to the independent calculations are the restored histories, cue and two-pointer losses, and native and short-reader controls.

## What is checked

- Require identical 16,384-token histories across readers and 236 distinct 256-token target sequences. Reset the posting table for each document and cache width. Expose a clean target ID only after choosing that position's successors. The first query sees 3,840 or 16,128 IDs. Subsequent queries can use previously observed target IDs.
- Store all prior successor positions for each exact four-ID key. Take the latest four and try exact suffixes from length 16 down to four. Tied successor IDs retain their multiplicity. Labels are compared to these votes after lookup. Overlap is legal when the successor is already visible.
- Form a joint likelihood for every prefix of each 256-token episode by averaging the two expert products. Consecutive log marginals yield the predictive log losses. Compare every result with the conditional mixture using only earlier evidence and check the episode regret bound.
- Verify coverage at both widths and all 49 estimates, direction counts, medians, domain means, leave-one-out summaries, intervals and decisions. Use identical seed-42 draws across all conditions. Each of 10,000 draws resamples 59 whole documents within each of four equally weighted domains. Floating estimates have absolute tolerance 1e-11.

The software verifies the teacher-forced lexical calculation conditional on the archived neural scores. It does not regenerate neural distributions, prove training-data independence, or estimate free-generation quality. A hit-conditioned decomposition can describe where gains arose. Using a hit to choose a prediction would leak the label. Both cache widths receive the same 16K neural scores.

## Commands

Run from the repository root with the original CPU environment. Supply the approved development roots and the frozen transfer report. The synthetic tests require only NumPy and the standard library.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m unittest discover -s experiments/icml2027/suffix_verify/tests
python -B -m suffix_verify --root "$ROUND_FOUR" --pilot "$PILOT" \
  --archive "$ARCHIVE" --report "$REPORT"
```

The real replay emits a pass or failure status. No prompts, document-level statistics or predictions are written.
