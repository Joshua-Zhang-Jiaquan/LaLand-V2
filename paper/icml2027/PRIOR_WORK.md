# Which claims need evidence?

This review accompanies the [working draft](main.pdf). It narrows the claims supported by the present experiments. It does not establish novelty by an absence of other work.

## How the reader relates to prior work

| Question | Documented precedent | What the current experiments can address |
|---|---|---|
| Can exact and linear reads cover disjoint entries? | [SLA, Eqs. 3–6 and Appendix A.6](https://proceedings.iclr.cc/paper_files/paper/2026/file/df77cca99e2785eafb5b2416d688ae24-Paper-Conference.pdf) assigns attention blocks to different paths in visual diffusion. [SPLA, `3.2](https://arxiv.org/pdf/2601.22379v1#page=4) computes the unselected linear contribution by removing selected blocks from a global estimate. | The pilot examines how changing the mass weight and the selected pages changes strict prediction and recovery. Removing the promoted contribution has direct precedent. |
| What about the denominator? | [Hoshi et al., Eqs. 9–10](https://arxiv.org/pdf/2604.05438v2#page=4) remove retrieved tokens from both positive-feature statistics before combining with exact contributions. | Test how accurately finite-precision subtraction works when a small background remains. The [operator evidence](../../experiments/icml2027/mass_replay/README.md) includes an error that a mass check misses. The stress examples do not invalidate results on the other authors' models. |
| Can many layers reuse one cache or one selection? | [YOCO](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract-Conference.html) shares a global cache. [Sun et al., Figure 1 and `2](https://arxiv.org/pdf/2606.06467v1#page=2) reuse a token-level selection and cache through cross-decoder layers. | Measure the consequences of holding a prefix page pair fixed through state updates and within-block reveals. Count all posting probes as well as K/V reads. A two-page result can require multiple searches. |
| Is 16-token retrieval optimal? | [HySparse2, Table 3](https://arxiv.org/pdf/2609.26368v1#page=9) compares individual tokens with 64-token blocks using 1,024 global and 128 local tokens. Finer selection helped on several retrieval tasks. | Our two older 16-token pages have a different budget. No granularity ranking follows. A future control would match the candidate inventory, inspected scores, exact token budget and local window. |
| How should recurrence be evaluated? | [Geiping et al.](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html) vary latent computation by repeating a recurrent block. [Schwethelm et al.](https://arxiv.org/abs/2604.21106v4) find that extra recurrence does not provide a full independent block's worth of capacity in their matched-depth study. | Report equal positions and equal cost separately. Keep the untied-depth comparison. S21 versus S31 at equal exposure is an early development observation. |
| Can looping improve generalization? | [Zeng et al.](https://arxiv.org/abs/2612.13385v1) report gains from partial weight sharing in a very large mixture-of-experts model fine-tuned on agent trajectories. | Sharing only experts, revisiting trajectories and fine-tuning an existing model differ from training the small, tied state cell. The studies motivate alternative outcomes. They do not determine the winner in this project. |

## Backoff and continuation

[Grave et al.](https://arxiv.org/abs/1612.04426v1) retrieve earlier hidden activations with dot products. [Infini-gram](https://arxiv.org/abs/2401.17377v4) uses suffix arrays over an external corpus to support unbounded n-gram backoff. [Kim et al.](https://arxiv.org/abs/2411.00066v2) combine exact matches and neural similarity within the input. Prior work already establishes prediction from earlier continuations.

The [short-key comparison](results/backoff.tex) isolates the incremental effect of adding one- to three-token suffixes after a four-token miss. Only the baseline comparison has a strictly positive simultaneous lower bound on packed histories. On the 16 shared texts, all four students improved under adaptive backoff. Qwen's gain remains unresolved and it still leads on mean loss. The evidence supports a development measurement with frozen scores. Claims about novelty, learned long-range reasoning or speed need separate evidence.

## What to claim in the current draft

The strongest result is an intervention in a fixed model. Better evidence coverage and lower answer loss need not improve exact generation. Identify the affected task and the number of independent documents. A counterexample on one model cannot establish how a different backbone will behave.

The [frozen F2 comparison](results/read_controls.tex) measures the immediate effect of the second query on ordinary development text. Its 16K interval includes both improvement and harm. The [separately trained readers](results/query.tex) can differ throughout the network. Neither comparison establishes a serving speedup. The raw-page equality checks use separate small classifiers on generated inputs. The aligned classifier failed when offsets differed or values were unseen. A [generated D2 arithmetic check](../../experiments/icml2027/diagnostic_summary/TABLES.md) failed its numerical tolerance and supplies no timing or language result.

Keep the matched-cost recurrence claim, long-distance recovery, generalization across training seeds, and comparisons with external models open. Resolve them using the [registered experiments](../../PLAN.md). Follow-up ideas in this note do not add arms to the 38-screen comparison or change the gates.

The bibliography uses the cited arXiv versions for preprints. Recheck the publication records and any later revisions before a submission decision.
