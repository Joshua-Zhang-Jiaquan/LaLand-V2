# Second development cycle

The new external target is Qwen/Qwen3.5-4B. Report the Base checkpoint separately for raw language modeling. The older 9B results and evaluation registry remain historical. All proposed transfer configurations count the entire model including both H and L, with 994,343,201 parameters. The limit is one billion for a flat model and two billion combined for H/L.

The first cycle found the right page but rarely produced a correct answer. Feedback had little measurable effect. This screen adds nonrotary content matching for the exact pages, independent gates for linear and slot reads, and feeds the final alignment directly to the copy head. All arms retain local causal mixing over 256 tokens, one historical search per block, the latest page, two retrieved pages and autoregressive output.

| Arm | Purpose | Primary comparison |
|---|---|---|
| B0 | Previous A4 local reader on the new development layout | Historical architecture anchor |
| F1, F2 | Flat writer, one or two updates | F2 against F1 |
| H1, H2 | Hierarchical writer, one or two updates | H2 against H1, H1 against F1, H2 against F2 |
| HF | Two updates with a fixed query | H2 against HF |
| HT, HD | Deterministic or denoising latent update with the same frozen teacher | HD against HT, HT against H2 |

The comparison with B0 measures the entire reader revision. It cannot isolate a single new gate. The teacher cost applies to each supervised comparison. HD changes latent initialization and the update rule together. No arm here uses token diffusion.

Use seed 42, a shared data order and 524,288 positions per update. Score 256 disjoint target spans in the original development documents, 40 fresh retrieval probes and the existing separate linked diagnostic. Keep confirmation and test data sealed. Profile 20 warmups and 100 measured steps on eight H100s. At each restart, discard and charge two probe updates, restore, then compare both credited updates with the probes on every rank. This tests local replay. It cannot guarantee an unchanged trajectory across hosts.

After all 512-step screens, extend at most four arms to 2,048 steps. Prioritize a matched single and two-read pair with the best joint causal loss and net recall, then its fixed-query control or a teacher-matched comparison if promising. Examine checkpoint costs, score differences at comparable hours, retrieval conditional on the page hit, and 4K to 16K loss changes. Require reproducible benefits including at least 0.5% relative causal loss reduction and five percentage points of net recall at matched cost before scaling. A single seed is exploratory. All original length gates, cost checks, confirmation requirements and external tests remain in force.

The private operation script prepares a wave, then previews and submits individual reviewed workers under the shared lease. The review script checks scheduler receipts, checkpoints, traces, replay evidence and paired inputs, emitting aggregates only. No repository automation dispatches jobs.
