# Read once, refine repeatedly

[Research plan](../../PLAN.md) · [Progress](../../results/icml2027/STATUS.md) · [Diagnostics](evaluation/README.md) · [Training](training/README.md) · [38 screens](campaign/README.md) · [Manuscript](../../paper/icml2027/README.md)

[Layout stress test](layout_transfer/README.md) · [Context cost audit](resource_audit/README.md) · [Fresh pair schedules](confirmation_schedule/README.md) · [Shortlist and clocks](nomination/README.md) · [Lexical snapshots](lexical_cow/README.md)

[Transfer budget](transfer_readiness/README.md) · [Calibration](transfer_qualify/README.md) · [Transfer review](transfer_training/README.md) · [Transfer operations](transfer_ops/README.md)

Use Python 3.12 with PyTorch 2.8, NumPy 1.26 and pytest. Run the CPU suite with `bash scripts/icml2027-check.sh` from the repository root. Neither an accelerator nor the training store is required for the suite.

## Reading the evidence

| Question | Reproduction entry point |
|---|---|
| Do token, router and teacher losses have the intended scale? | [Objective screens](../../results/icml2027/objective/README.md), [target preflight](ops/LATENT.md) |
| Does the fixed read contain the evidence and can the decoder use it? | [H100 intervention results](../../results/icml2027/screens/CONDITIONAL.md), [second-page search](bridge_probe/CONDITIONAL.md), [reader replacement](../../results/icml2027/screens/CONTENT.md) |
| When does an extra page harm copying? | [Synthetic alignment](chain_pointer/README.md), [companion ablations](pair_pointer/README.md), [training packets](chain_transfer/README.md), [development addresses](chain_dev/README.md) |
| Can one retrieved pair support both the neural model and copying? | [Paired replay](shared_dev/README.md), [training-only abstention rule](copy_calibration/README.md), [observed failure](../../results/icml2027/screens/CALIBRATION.md) |
| How much projection work could logit retention avoid? | [CPU parity and projected cost](vocab_probe/README.md), [synthetic GPU qualification protocol](vocab_qualify/README.md), [streamed vocabulary conversions](stream_cast/README.md), [native update comparison](stream_update/README.md) |
| Do exclusion, state updates and chunking agree with an independent reference? | [Numerical review](mechanism_audit/README.md), [65,536-position operator qualification](long_probe/README.md) |
| How do tied updates, hierarchy, and the token decoder affect prediction? | [Matched runs](../../results/icml2027/screens/README.md), [trajectory checks](analysis_dev/README.md) |
| Could prefill randomness change a persistent latent carry? | [S24 paired sensitivity protocol](seed_dev/README.md) |
| How are costs and checkpoint identities matched? | [Finalist rules](finalist_dev/README.md), [separate serving measurements](finalist_worker/README.md), [audited finalist handoff](phase_c_handoff/README.md) |
| How are the six fresh confirmation runs admitted? | [Three paired seeds and parent admission](phase_d_parent/README.md) |
| Can a passing 16K parent start longer training? | [Gated continuation and 120-update review](long_training/README.md), [131K preflight](long_dev131/README.md), [later stages](staged_training/README.md) |
| Which panels remain sealed? | [Confirmation](confirmation/README.md), [cost and distant-answer audit](claim_audit/README.md), [benchmarks](benchmark_review/README.md) |

The original screen code runs from release `a721636`. Only S23 and S24 use the separately verified placement release `ebdcad0`. Preserve those exact releases for continuation. The screen measurements do not establish a benefit beyond 16K. A controlled longer-distance claim requires the separate gates in the research plan.

## Frozen diagnosis

Use the four immutable `configs/diag-*.json` specifications in phase A. The first three checkpoints are the matched A/B screens and the preselected later B snapshot. The fourth is eligible only after B commits the 16K-stage endpoint. The first binding per document must reproduce the pilot's original development retrieval trial where available. Compare the forced correct read against a forced wrong read sharing the identical companion page. Use the sign and paired interval of the first-pass four-token NLL contrast together with exact generation to separate problems in answer use and routing. A positive contrast alone does not show a deployable benefit.

## Objective screen

Six paired 512-update development runs start from the same random initialization. Keep the 10B optimizer horizon throughout. `a` and `r` toggle answer and router normalization. With a flag off its coefficient is divided by 16,384. Turning both off preserves the legacy task ratios, with an overall rescaling before clipping. The weight suffix is a percentage. Every run includes restoration at steps 1 and 2, a timed profile, a step-128 checkpoint, a one-trainer-H100-hour checkpoint and a step-512 checkpoint.

| Configuration | Answer coefficient | Router coefficient |
| --- | ---: | ---: |
| a0r0 | 0.01 / 16384 | 0.05 / 16384 |
| a1r0 | 0.01 | 0.05 / 16384 |
| a0r1 | 0.01 / 16384 | 0.05 |
| a1r1 | 0.01 | 0.05 |
| a1r1-w5 | 0.05 | 0.05 |
| a1r1-w10 | 0.10 | 0.05 |

The step-512 endpoint is the primary development comparison. Report English and Chinese linked first-token NLL and exact recovery on the fixed 40-document probe, plus the equal-domain prefix-only first-token NLL on 256 documents. The latter samples eight block starts per document. Report masked CE separately. All effects use paired document resampling within domain. Limit candidates to a 2% relative short-context loss regression in each domain versus a0r0. Prioritize evidence use when selecting the objective for the mechanistic studies. Rank admissible recipes by net exact, lower linked first-token NLL, then lower equal-domain first-token NLL. Retain a0r0 as the reference. Evidence use still requires a correct-versus-wrong read check. If the decoder remains insensitive to accessible evidence, investigate supervision before advancing the architecture. Screen intervals are exploratory. Confirmation requires matched costs, additional seeds, the locked panel and the thresholds in the plan.

## Reproduction and safety

The repository holds immutable experiment definitions, code and aggregates. The private store holds raw data, scheduler templates, per-example scores and model payloads. The single authorized operator first reads live status with the following command in the training environment.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -m dispatch_guard ops --private "$PRIVATE" --pilot "$PILOT"
```

The [shared dispatch guard](dispatch_guard/README.md) also covers restarting and temporarily omitted jobs. An explicit `--submit path/to/spec.json` requests one worker. It requires the verified private project template, a published source release, a clear lease, the legacy hold and remaining resources. Every accepted job runs from a digest-checked snapshot. The controller counts queued and running commitments on the shared training group, including the pilot. A fresh submission cannot replace an ambiguous receipt. The scheduler records actual GPU-hours at termination. Reservations for pending jobs count at their maximum duration until reconciled. Never use CI to schedule training.
