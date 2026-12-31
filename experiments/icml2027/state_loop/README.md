# Predictive state refinement with one fixed read

Can a small shared transition improve causal language modeling and distant reasoning at low incremental cost? The [original sampler](../../../laland/model.py) separated the prefix condition from the evolving state. This implementation preserves that distinction and uses an autoregressive decoder so every token has a causal likelihood.

## Which state changes?

The [round four reader](../cycle_four/reader.py) makes one learned cell update. Its second query changes the predictive state via gated differences of linear and exact content. It also changes a pointer bias. If the two queries are identical the second update vanishes. The archive and linear memory remain unchanged until clean tokens are committed. This tests a specific query correction. It cannot identify the effect of calling the transition cell twice with a fixed condition.

The [development diagnostic](../../../scripts/icml2027-cycle-four-mechanism.py) crosses the original and corrected predictive states with the original and corrected pointer biases on each frozen F2 or H2 checkpoint. It compares the same 236 suffixes, exact greedy outputs on 40 cases, and base-model NLL with copying disabled. Disabling the pointer must erase any effect of changing only its bias. The recomputation used for this intervention is excluded from serving benchmarks. The copy head can still depend on the hidden state, so the pointer-disabled comparison is essential.

## Direct comparison

All four [recipes](recipe.py) share the flat writer, one lexical lookup, corrected FP32 linear attention, two historical pages plus the latest page, one set of slot weights, one pointer bias, an autoregressive decoder, the same training-only teacher, and seed 42. The condition comes from the prefix and stays fixed within the loop. The predictive state has 32 slots of width 160 for the 200M model or 256 at 1B scale. It is local to this prediction. The model writes clean tokens only once. All four start with identical weights, 200,693,443 parameters at development scale and 994,395,715 in the larger configuration.

| Pair | Initial state | Transition | Primary comparison |
|---|---|---|---|
| P1, P2 | Zero | Add the predicted velocity divided by the number of steps | Two steps against one |
| D1, D2 | Stateless Gaussian | Cosine DDIM with a velocity prediction | Two steps against one |

For N steps, let δ = π/(2N) and θ = (N − i)δ at zero-based step i. The same time-conditioned cell predicts v from the current state z and the fixed condition. D uses z′ = cos(δ)z − sin(δ)v and predicts a clean endpoint cos(θ)z − sin(θ)v. P uses z′ = z + v/N and predicts z + (N − i)v/N. The auxiliary loss averages endpoint error against a detached projection of the frozen teacher. Clean targets are absent from inference. The existing trainer uses the configuration value `refinement="diffusion"` for all teacher-supervised arms. The explicit `dynamics` field distinguishes residual and DDIM updates. This is continuous latent denoising under endpoint supervision. The decoder does no token diffusion.

## Decisions and costs

The paired comparisons require identical training order, 10B positions per staged run and at least 500 aggregate credited H100-hours per round. Count all teacher execution, validation, I/O and retries in billed cost. Verify 20 warmups and 100 timed updates at every width. The four direct recipes are implemented and CPU-tested. They have no active GPU allocation. Launch requires reconciliation of the ongoing round, a new source release and development panel, and sufficient capacity and remaining budget.

Use identical strict-prefix suffixes to score causal NLL and bytes. Compare intact, shortened, shuffled and evidence-removed prefixes. Include indirect bindings, changed records and arithmetic requiring distant evidence. Score novel answers separately from copied spans. Test feedback removal, pointer removal and forced evidence. Record prefill and decode time, time to first token, peak memory, growing archive size, throughput and GPU-seconds per correct answer at batches 1 and 8. Compare exposure and measured cost separately. Report the teacher overhead at training time. Single-seed gains are exploratory. Preserve sealed panels until admission.

## CPU checks on December 31

Run `python -m state_loop.preflight --teacher-root "$TEACHER_ROOT"` against the private training archive. The check verified the original checkpoint digest and receipt, then ran BF16 forward and backward on a synthetic 320-token row in each of the four full development models. Every trainable tensor received a finite gradient. The teacher remained frozen.

With no arguments, the [same check](preflight.py) exercises synthetic BF16 training, backward and an AdamW update using the 58,851-parameter test configuration. P2 passed at widths 16,384, 65,536 and 262,144. D2 passed at 15,936, 131,072 and 524,288. Each isolated forward uses one generated row. These checks omit rank scheduling, production capacity and long-context accuracy.

The initial preflight used a packed path for both short widths. The actual eight-rank schedule uses a global batch of 32 at 16,384 positions and 16 at 15,936. Only the first meets the trainer’s packing rule. The [corrected check](tests/test_preflight.py) captures the actual forward options from the trainer for each of the four recipes across all six shapes. Two new CPU runs with the scheduled packed policy at 16,384 and four streamed segments at 15,936 produced the same sample digests. Each digest covers 3,219 values from model weights, Adam moments and step counters. Reproduce the [short-width records](preflight-short.json) on a single CPU thread with the original numerical environment.

```sh
python -B -m state_loop.preflight --width 16384 --width 15936 \
  | python -BS -c 'import json,sys; print(json.dumps([json.loads(x) for x in sys.stdin],indent=2,sort_keys=True))' \
  | cmp - state_loop/preflight-short.json
```

## Training and scoring integration

The [student trainer](train.py) uses the 10B-position update schedule, checkpoint replay and width-specific qualification checks. It binds one teacher checkpoint to all four arms. The 16K development gate compares the student at update 8,834 with its own update 128. At 8,834 the same model also supplies the original-panel reference for later widths. The 65K and 262K gates retain the additional 131K check. The [worker entry point](worker.py) rejects any change in teacher, seed, arm, dynamics, stop or phase. No scheduler runs from this package.

The [development panel](layout.py) draws positions 17,152 through 17,407, indexed from zero, from the same authenticated documents. Each 16,384-token window ends at the last scored position. The inventory excludes every 256-token match in the previous four target blocks, including matches across block boundaries. It also excludes repeated new targets, incomplete windows and special tokens without a byte length. Fresh suffixes from these documents remain development evidence.

| Domain | Short | Special | Duplicate | Unused for balance | Scored |
|---|---:|---:|---:|---:|---:|
| English | 2 | 0 | 0 | 4 | 58 |
| Chinese | 6 | 0 | 0 | 0 | 58 |
| Mathematics | 6 | 0 | 0 | 0 | 58 |
| QA | 1 | 2 | 3 | 0 | 58 |

On December 31 the [offline check](check.py) regenerated the two panel commitments, verified the real teacher payload and tokenizer package, and accepted the four initial configurations. The balanced panel contains 232 documents and 59,392 scored tokens. The 40 repeated-span probes measure retention only. The comparison still needs a frozen GPU release, admission under the shared campaign limits, and on-device qualification before sustained training.
