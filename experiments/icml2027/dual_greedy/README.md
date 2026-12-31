# Greedy decoding with the trained pointer and an exact suffix cache

[Protocol](DESIGN.md) · [CPU adapter](f2.py) · [Sparse inference](__init__.py) · [Original lexical rule](../suffix_cache/DESIGN.md)

The decoder accepts token IDs. The F2 adapter runs the network to obtain vocabulary logits and aligned pointer terms. It never consumes input likelihoods, target-derived candidate lists or a saved score trajectory. No worker or training entry point is installed.

## Calling the decoder

Supply an authenticated CPU cycle-four F2 in evaluation mode. The caller owns checkpoint verification. The adapter checks architecture and mode only. This example uses the caller's prompt and continuation IDs. Keep the same arithmetic context throughout a session.

```python
import torch
from dual_greedy import Session
from dual_greedy.f2 import F2

with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    decoding = Session(F2(net), prompt, horizon=4096)
    output_ids = [step.id for step in decoding.generate(64)]
    scoring = Session(F2(net), prompt, horizon=4096)
    losses = [step.nll.posterior for step in scoring.teacher_forced(continuation)]
```

Consume the iterators in order. Each step returns the absolute zero-based position, accepted ID, greedy ID, four accepted-ID losses in nats, pre-update log odds, candidate count and lexical availability. Calling either method again continues from the accepted prefix. Use a new reader and session for each document. The API generates the requested number of IDs without EOS handling, sampling or a chat template.

## Probability and order

Let V be the normalized full vocabulary distribution, C the trained pointer pooled by valid ID, and g its aligned copy gate. The neural base is P = (1 − g)V + gC. A valid ID zero can share its numeric value with invalid padding. Only valid slots contribute. The original head sees all 32 alignment features. Its tied vocabulary projection uses only the hidden channels.

The lexical distribution R counts all longest ties in the four most recent eligible postings. Without a posting every rule equals P. Otherwise the fixed expert is Q = (P + R)/2. For expert weight w the final distribution is (1 − w/2)P + (w/2)R. The `base`, `fixed` and `static` rules use w = 0, 1 and ½. The default `posterior` rule starts at ½ and adds log Q minus log P of each **accepted** ID to its log odds after scoring. Both histories receive that same ID. The index rolls across 32-slot neural commits and 256-ID odds resets. Only scored IDs count toward the next reset.

Every ID outside the two sparse supports receives the same positive multiple of V. Its score is bounded by the score at the global vocabulary maximum, which can itself receive additional mass. The algorithm compares the lowest-ID vocabulary maximum and the union of both supports. Exact score ties use the smallest ID. It preserves tiny base probabilities in log space and handles zero expert weights via infinite log odds. It requires a finite log keep probability, as in a finite trained gate.

## Synthetic CPU checks

From the repository root, the following commands run the nine tests and reproduce the separate tiny-reader diagnostics.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s experiments/icml2027/dual_greedy/tests -v
python -B -m dual_greedy.tests.test_f2
```

Each tiny F2 comparison used generated weights at seed 42, a 92-ID partial prompt, three teacher IDs and nine free-running IDs. All 12 positions had a lexical match. The dense oracle independently expands both sparse components over the vocabulary. The native comparison uses the original pointer-enabled `predict` path at each identical visible prefix. Errors below are maximum absolute differences in nats over all vocabulary IDs.

| CPU mode | Dense FP64, all rules | Native FP32 scoring, neural base | Native base greedy disagreements |
|---|---:|---:|---:|
| FP32 | 8.89 × 10⁻¹⁶ | 7.05 × 10⁻⁷ | 0 / 12 |
| BF16 autocast | 1.78 × 10⁻¹⁵ | 5.00 × 10⁻⁷ | 0 / 12 |

The FP64 path renormalizes small residuals in pointer and gate terms and recomputes the full vocabulary denominator. Native FP32 uses a dense log-softmax, grouped scatter corrections and another normalization for scoring. Numerical differences remain. Near ties can change the winner. No equality with vectorized development losses is assumed. A separate native free-run test generated the same six IDs and identical next-block native logits after committing them. The generated 4,096-ID episode also matched the existing suffix engine over its 256 teacher targets. The 248,070-column stress test uses synthetic logits only.

## Timing handoff and limits

Beyond the model, the lexical index holds O(H) state for horizon H up to 65,536. It keeps four postings per key and compares at most four histories of sixteen IDs. The scorer borrows one contiguous vocabulary vector, scans all V entries for the maximum and normalizer, and uses at most 8 KiB of fixed FP64 workspace plus O(S) sparse storage. S is at most 37 candidate IDs. The candidate sort costs O(S log S). Model memory, the 4,096-ID prefill chunks and any caller-retained output are separate. The neural archive still grows with its own context.

For end-to-end timing, compare native greedy `predict` with a new posterior session on matched prompts and fixed output counts. Include cache construction, partial blocks, full commits, all model calls and host work. Separate prefill time, first ID and steady decoding. Also teacher-force the same continuation to isolate costs under equal histories. Selecting `rule="base"` still accounts for the overlay, so time the original reader separately. The prototype runs a full 32-slot denoiser per predicted ID and uses Python and NumPy on CPU. This exercise establishes no trained quality, wall-clock advantage or GPU performance.
