# Gated sparse attention for block diffusion

[**Eight-bit prototype and synthetic error measurements**](PRECISION.md) · [Low-precision code](low_precision.py)

**Research question.** Can a model learn which old information to forget, yet recover precise token values for a few selected pages using one routing decision per denoising block?

[Experiment design and V2 handoff](EXPERIMENTS.md) · [Reference implementation](reference.py) · [Tests](test_reference.py) · [Planned arms](arms.csv)

This branch contains an operator and an experiment proposal. No model in the [V2 results](../../results/hl-nex-context/ROUND2.md) was trained with this operator. The code is isolated from data preparation, training and scheduling. The name GSLDA is a working abbreviation for gated sparse linear diffusion attention.

## One block, four reads, one commit

1. Encode the committed prefix causally. Keep positive linear features and a small archive of exact 16-token key/value pages. Plan the next 32 positions from committed states alone.
2. Reserve the newest page and choose up to two other distinct pages. Remove their **surviving** contributions from the background. Cache this partition once for the block.
3. For each of four denoising passes, combine the background with exact attention over the selected prefix and the current noisy block. Recompute query vectors, active keys, values, scores and normalization at each pass. Intermediate predictions never update the persistent prefix.
4. Commit the final clean block once. Training may use a clean target for the loss and detached teacher diagnostics. Routing inputs must exclude it.

## A removable gated state

For a single head, let $\phi(x)=\sqrt{d/2}[\operatorname{softmax}(x),\operatorname{softmax}(-x)]$ and append a one to each value, $\bar v_i=[v_i;1]$. Use a positive scalar write $w_i=\sigma(W_w x_i)$ and elementwise log decay $\ell_i=-\operatorname{softplus}(W_d x_i)$ in feature space. The final column of the state stores mass.

$$
M_i=\operatorname{diag}(e^{\ell_i})M_{i-1}
    +w_i\phi(k_i)\bar v_i^\top,\qquad M_0=0,\qquad L_i=\sum_{j=1}^i\ell_j.
$$

Each retained token stores its write gate and clock at the time of the write, along with its key and value. The current token is written **after** decay. For selected prefix indices $R$, form

$$
M_{\setminus R}=M_n-\sum_{i\in R}w_i
\left[e^{L_n-L_i}\odot\phi(k_i)\right]\bar v_i^\top .
$$

Unrolling the recurrence multiplies write $i$ by the product of decays from $i+1$ through $n$. The product is the exponential above. Subtraction therefore removes precisely those terms when the gate trajectory is held fixed. It does not undo their indirect influence on later representations. Setting every decay and write to one recovers the additive limit.

For query $q$, let $A$ be the active block and let $c(q)>0$ calibrate the two partitions. Form the row

$$
r=c(q)\phi(q)^\top M_{\setminus R}
  +\sum_{i\in R\cup A}\exp(q^\top k_i/\sqrt d)\bar v_i^\top.
$$

Return the value coordinates divided by the final mass coordinate. Selected history receives ordinary softmax logits even if its linear weight decayed. Test the alternative that also discounts selected tokens to measure the effect of restoring old evidence. The operator is exact for this mixed kernel in real arithmetic. Dense softmax over every historical token is a separate baseline.

**Relation to [V2 Muir](../../laland/muir.py).** The reference borrows selective decay and writing. Muir also erases a content-dependent prediction from memory. Its later updates mix feature coordinates, so a diagonal clock cannot transport those writes. For full Muir, test a parallel residual $o=o_{\mathrm{hybrid}}+\sigma(W_g q)\odot W_m o_{\mathrm{Muir}}$ with a zero-initialized output projection. This control can represent overlapping information. The disjoint-partition proof only applies to the diagonal branch.

## Learn a shared pair from token loss

Use pair logit $s_i+s_j$ for two distinct eligible pages, excluding the reserved newest page. With 16 candidates there are at most 120 unordered pairs. Select the highest scoring pair for inference with deterministic tie handling. When fewer than two candidates exist, read all available candidates and skip the pair loss.

For training, draw a pair $P$ from the softmax of pair logits. Compare it with the fixed two nearest eligible pages $B$ on **the same masks and target block**. Draw uniforms $u_j$ once per block. At step $t$ mask slots with $u_j<t/4$. Use the average per-position masked cross-entropy divided by $t/4$, then average over the four steps to obtain $J(P)$. Minimize the following gradient surrogate on router parameters with a frozen backbone first.

$$
\mathcal L_{route}=\operatorname{stopgrad}(J(P)-J(B))\log\pi(P\mid\mathrm{prefix}).
$$

The baseline is independent of the sampled action conditional on the prefix and the corruption. Its expected score gradient is zero. More expensive pairs receive less probability under gradient descent. This estimator targets the expected sampled-pair cost. Evaluate deterministic top-two routing separately. Teacher-forced nested masks also require a separate free-generation test. Record the cost of both denoising paths, estimator variance and the frequency of zero advantages.

## Bounded archive design

Start with disjoint quotas of 8 recent pages, 32 multiscale history pages and 128 content-selected pages. Deduplicate by global page ID. Always include the newest page. Move pages deterministically through the quotas, keep one representative per configured age band and fill content slots by a fixed-budget score. Resolve ties by recency. Eviction discards exact recovery metadata while the decayed write remains in the background. Compare 3 versus 5 total page reads and log misses due to eviction separately from selection misses.

For fixed width, archive capacity, page size, active block length and number of passes, scanning a capped archive gives bounded per-block history work and linear processing in stream length. The archive needs up to 2,688 exact token records per head, including the write and decay metadata. Count the states, clock, rotary tables, scratch buffers and index too. Searching every completed region in an unlimited archive violates this bound.

### Cancellation and a possible streaming implementation

In a 64-token synthetic case, halve every feature each step, keep unit writes and select the newest 48 tokens. With zero keys in two dimensions the true remaining mass per coordinate is $(1-2^{-16})2^{-48}$. FP32 subtraction loses that contribution. The cancellation test reproduces this failure and verifies the reference replay using `exclude_on_write=True`. The replay applies all decays while skipping selected writes. It requires the original prefix, so its work grows with context.

A possible bounded implementation keeps **only evicted writes** in a decaying background state. On eviction, transport the outgoing page to the current clock and insert it into that state once. To form a read, add the surviving writes of every unselected resident page. Exact residents bypass the background. This avoids near-equal subtraction and trades it for a scan of the capped archive. Avoid reinserting evicted IDs without a proven removal rule. Benchmark it against subtraction for equal capacity, precision and selected IDs. This variant remains a proposal.

## Correctness and scope

From this directory with PyTorch installed, run

```sh
OMP_NUM_THREADS=1 python -B test_reference.py -v
```

The tests compare FP64 and FP32 outputs and gradients with an independent per-token sum, check reuse with new queries, exercise the additive limit, empty and full selections and malformed IDs, and verify the expected routing gradient by enumeration. The reference accepts a known set of selected tokens and loops over the prefix for clarity. It has no optimized kernel, trained gates, eviction policy or end-to-end decoder. Its backward graph grows with sequence length.

Before deployment, measure cancellation on long histories, nearly empty backgrounds and extreme decays against a direct FP64 computation. A nonpositive residual mass raises an error. Positive mass can still be inaccurate. Test rebasing the clocks and higher-precision accumulation before claiming numerical stability. Gate values and selected IDs must agree under incremental and segmented execution.

## Prior work and claim boundary

[Scatterbrain](https://arxiv.org/abs/2110.15343) and [SPLA](https://arxiv.org/abs/2601.22379) establish sparse and low-rank combinations and residual linear correction. [Block Diffusion](https://arxiv.org/abs/2503.09573) and [Retrofitting Linear Attention into Diffusion Language Models](https://arxiv.org/abs/2608.06628) motivate the block and prefix split. [FlashBlock](https://arxiv.org/abs/2602.05305) studies cross-step reuse and [DUET](https://arxiv.org/abs/2611.09239) reuses a historical subset across steps. The proposed contribution to investigate is the combination of removable decayed writes with a causal, loss-trained shared selection. Novelty, speed and improved quality require separate evidence.
