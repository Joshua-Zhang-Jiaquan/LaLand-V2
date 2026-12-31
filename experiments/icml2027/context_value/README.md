# Is the improvement specific to the extra 12K tokens?

Use the 236 unsealed round-four suffixes. Each suffix has 256 targets and is scored once with 4,096 total positions and once with 16,384. The four domains each supply 59 documents. Each checkpoint of every arm must use the identical targets, byte counts, token budget, release and registered initialization. The reviewer replays the ordered training prefix, checks sidecar and receipt linkage, regenerates both panel commitments and recomputes the development summaries. This reads training metadata and the development inventory. It does not load checkpoint weights. Retention of a sidecar alone cannot prove the payload still exists.

Report three paired quantities in nats per target.

- Context gain is short NLL minus long NLL for one model.
- A model gain at a given length is the comparator NLL minus the candidate NLL.
- Extra context gain is the candidate's context gain minus the comparator's. A reader that improves equally at both widths gets zero.

Form each contrast within documents before resampling. Draw 10,000 bootstrap samples of whole documents within domain with seed 42. Report the 2.5th and 97.5th percentiles. Document means, medians, win counts, domain estimates and the four model comparisons are descriptive. Documents and checkpoints are reused. These intervals describe this one training seed and carry no multiplicity or repeated-look adjustment. They do not estimate training variability or admit a candidate to confirmation.

## Reproduction

Use the same imports as the round-four trainer and a registered initial ticket. The commitment for intermediate checkpoints covers the same language rows as the one with retrieval trials. Their overall hashes differ because the latter includes 40 additional probes.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m context_value --root "$ROUND_FOUR" --pilot "$PILOT" \
  --expected "$TICKET_SHA256" --step 128 1024
```

The [early comparison](early.json) uses 67.1M and 536.9M positions per arm. At update 1,024 the flat correction improves 16K NLL by 0.05579 and 4K NLL by 0.05677. The corresponding difference is −0.00098 [−0.00330, +0.00135]. At step 128 the same flat correction worsens 16K NLL by 0.00789. The hierarchical correction at step 1,024 has positive extra context gain of 0.01040 alongside a much larger absolute 16K regression of 0.32222. An improved context difference alone cannot establish useful language modeling.

Keep the promotion criteria fixed. Recheck at the retained 2,048, 4,096, 6,144 and 8,834 updates. Correct use of distant records also needs removal, substitution and composition controls. A longer input alone cannot show that a model used the right facts.
