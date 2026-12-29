# LaLand-V2 · ICML 2027 evidence log

[Protocol](../../PLAN.md) · [Legacy training results](../hl-block200/README.md)

## 2026-12-29 06:21 UTC

The existing B pilot is training at 16K on eight H100s. The research branch starts at a verified snapshot of the pilot code. The original dataset audit used the first packed worker. All 111 release manifests match the recorded inventory. The retuned worker has a different source digest, as recorded in the step-1,024 receipt.

Pinned matched A and B step 128 plus B step 4,736 before normal checkpoint pruning. The three payload digests matched their receipts. No new architecture, retrieval, validation or scaling claims are implied. The development objective and routing interventions come first. Confirmation and test remain sealed.

## 2026-12-29 06:42 UTC

The latest verified pilot export covers [A through update 128](pilot/A.json) and [B through update 5,504](pilot/B.json). B processed 2,885,681,152 positions. Its four-domain masked development CE was 6.6308 and block-start NLL was 4.9521. The latter samples one token per block. Full suffix evaluation is separate. The original worker continues under its existing stage gate.

The [first frozen development intervention](phase-a/README.md) found a 0.1258-nat advantage for forced correct over forced wrong evidence on CPU. Exact generation and learned retrieval still require measurement. The matched GPU diagnostics are queued. The six [objective comparisons](../../experiments/icml2027/README.md) are specified before observing their results.

The [architecture](../../experiments/icml2027/architecture/README.md) includes diagonal gates, sparse corrections, indexed routing, local and persistent state refinements, and independent hierarchy and token-decoder controls. The integrated CPU suite passed 71 checks. New hardware profiles and long-range evidence remain pending.

## 2026-12-29 06:47 UTC

The [training-only semantic audit](../../experiments/icml2027/training/audits/nex-10b-bindings.json) verified 111 payload digests and 1,319,104 annotated answers across the ten-billion-position curriculum. These include 527,648 span, 329,776 two-hop, 197,856 update and 263,824 arithmetic cases. This establishes data alignment. It says nothing about model accuracy.

The integrated research training and evaluation suite passed 91 CPU tests. The [linked development panel](../../experiments/icml2027/evaluation/README.md) contains 512 fresh answer instances. Training uses evidence IDs only in auxiliary losses. A pinned, detached teacher is required for latent denoising. GPU qualification remains pending on these new paths. The original pilot passed step 6,000 in its first stage.

## 2026-12-29 06:53 UTC

The [B-4,736 H100 replay](phase-a/README.md#first-h100-replay) confirms that a correct page helps loss but fails to recover an exact answer in 80 trials. Only one of the 80 live selections found the target. The current decision is to measure the six objective screens before architecture selection. No long-context promotion is authorized.

The [packed path](../../experiments/icml2027/architecture/PROFILE.md) reuses gain features and BF16 vocabulary casts with FP32 gradient accumulation. [Long-context capacity](../../experiments/icml2027/evaluation/LONG_CONTEXT.md) supports a controlled constructed panel at the metadata level. Natural-document coverage above 262K is insufficient for the intended independent panel. The integrated CPU suite including execution telemetry and [statistical review](../../experiments/icml2027/evaluation/DECISIONS.md) passed 126 tests. No sealed cases were opened.
