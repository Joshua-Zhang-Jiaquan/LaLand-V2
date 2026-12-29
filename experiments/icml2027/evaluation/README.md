# LaLand-V2 development evaluation

## Phase A · frozen pilot

Run one frozen pilot checkpoint at a time on a single 8× H100 node. Use the repository root and a private empty output directory. Send launcher logs outside the output directory. Set `DATA` to the existing hl-block200 data root, `CKPT` to a stable checkpoint with its sibling JSON receipt, and `OUT` to a fresh directory. The script never changes the checkpoint.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
    --module evaluation.diagnose --checkpoint "$CKPT" --data "$DATA" --out "$OUT" --repeats 2
```

This entry point accepts the original A and B 128-step screens and B continuation from the three audited trainer revisions. It checks the checkpoint digest, embedded metadata, pilot source, configuration, optimizer presence, cursor and data release lineage. Every rank verifies the pinned development panel. No sealed set is loaded. Require `complete.json` and matching digests for both outputs before reporting results. Keep `trials.json` private. It contains synthetic bindings, individual predictions and probe fingerprints. Only `diagnostic.json` contains publishable aggregates.

The first repeat reproduces the historical development probe on 20 English and 20 Chinese documents at 16,384 positions. Repeats draw fresh bindings and reveal orders on those same documents. Each trial compares intact evidence, evidence removed, a later update, and an unrelated binding under the same reveal noise. Unchanged pilot H computes a prefix-only plan. All interventions operate on the subsequent L history read.

| Mode | History available to L |
| --- | --- |
| learned | Most recent page and learned pair, plus corrected background |
| oracle / wrong | Most recent and one common learned page with either the target or a random incorrect page |
| recent3 / recent1 | Most recent three pages or one page |
| shuffle | Learned selection with values rotated by one token across the two distant pages |
| linear_only | All history in the linear background |
| sparse_only | Learned selection with zero background |

Whenever pages change, the script subtracts the new selected writes from the preceding state and recomputes the background count. The shuffle uses the actual original writes for subtraction. With evidence removed, the oracle reads the original location, now filled with unmodified text. Forced reads use known locations for diagnosis only. A change in oracle behavior cannot establish learned retrieval.

The intact targets span four tokens. `nll` is their mean first-pass fully masked cross-entropy in nats, `first_nll` scores the next token, `exact` scores the four-token generated answer after the pilot reveal schedule, and `matches` counts matching tokens out of four. Hits distinguish the four coarse regions, 16-page candidate list, and two selected distant pages. Net exact subtracts removed-evidence exact. Confidence intervals use 10,000 paired bootstrap draws by document within language after averaging repeats. These development results cannot authorize scaling or a long-context claim on their own.

Run the isolated CPU test suite with the same import paths.

```bash
OMP_NUM_THREADS=1 python -m pytest -q experiments/icml2027/evaluation/tests
```

## Matched development scores

`evaluation.development.evaluate(m, root, rank, world, n, retrieve)` returns one shard of the development panel. `aggregate(parts)` verifies every shard and returns a report. `select(a, b)` compares strict causal NLL using a stratified paired document bootstrap. `gate(report, reference)` applies 14/20 region hits and two net exact recoveries independently in English and Chinese. The short-context 2% regression limit applies separately in English, Chinese, math and QA. The short-context check uses causal NLL and, for diffusion, internal masked CE as well. Recent-only, bounded and indexed arms label region coverage induced by the final shortlist separately from explicit coarse top-four lookup.

The 256-document development panel uses 64 equal-length suffixes each for English, Chinese, math and QA. Every score uses the same last 256 tokens of the first 16,384 positions, once with 4,096 positions and once with all 16,384. The model sees the clean earlier blocks via exclusive prefix preparation. Diffusion predicts slot k with only its preceding slots visible at level ceil((32−k)/8). The causal decoder shifts clean labels internally and masks future attention. Perplexity and bits per byte derive from causal NLL only. Byte counts use the pinned ByteLevel tokenizer at `hl-next16/raw/tokenizer.json` beside the pilot data root, counting split UTF-8 bytes exactly and rejecting special tokens. The `denoise` field is null on causal decoders.

At retrieval checkpoints above 16K the same code scores the last 256 positions of 40 constructed streams with a short prefix and the requested context. It reports these separately. The 40 development binding probes retain the historical varying insertion positions. At 524K all of their gaps exceed 262,144. These probes use constructed data and remain distinct from independent locked trials.
