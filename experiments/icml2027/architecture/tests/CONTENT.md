# Does a copy reader follow the key when the page order changes?

This is a synthetic mechanism diagnostic confined to the test package. The architecture release, registered experiments and training recipes are unchanged. It extends the [fixed-offset failure](../RANK.md) with fresh randomized source positions and a stricter key-change intervention.

## Controls

Each tiny network has 52,961 parameters, of which 51,937 are trainable. The three models use the fixed boundary-weighted [lexical selector](../LEXICAL.md), the original H/L backbone and the four-pass token decoder. The selector sees only the completed prefix. Live predictions never use evidence labels. The same clean 480-token prefix is followed by a fully hidden answer block. Greedy generation uses matching reveal seeds. The score requires all four distinct reply tokens to be correct.

The original reader addresses source values with a learned query and page-specific offsets. The second model uses the same reader but flips the two selected pages with independent probability one half during training. The third uses a content reader in [content_probe.py](content_probe.py). Its 8,192 learned address weights exactly replace the original tiny address parameters. The same sigmoid gate and duplicate-aware vocabulary mixture remain active. All models receive gradients only from the four answer positions in each query block.

The content reader compares the 16 tokens of the most recent complete page against each selected 16-token page. For each historical page separately the comparison matrix has one channel per visible token and one column per historical token. A learned causal convolution maps 16 channels to 32 answer slots. The same filters score both pages and all possible source positions. They use only matches at or before each candidate source token. There are no page rank features, key length, reply positions or task labels in this computation. The address weights start at zero. The slot and visible-channel dimensions still allow a learned dependence on query and answer alignment.

For one block the comparison uses 512 token equalities. The convolution has 262,144 useful multiply-accumulates. This diagnostic pads symmetrically and discards extra outputs, so the dense convolution has 507,904 multiply-accumulates before slicing. The reader computes the scores once across all reveal steps. The feature is literal token equality. Semantic relatedness, multi-hop lookup and values beyond a selected page require other mechanisms.

## Experiment

Seed 740 fixes initialization, and all arms share 400 updates with eight fresh synthetic 512-token rows each. This is 1,638,400 positions per model. Each row has four queries, each with its own eight-token key and four distinct reply tokens. Every candidate binding and distractor starts at a uniformly sampled slot from {0, 2, 4} within its page. Keys and replies stay contiguous. The training vocabulary has separate key, reply and filler subsets. AdamW uses a learning rate of 0.003, betas of 0.9 and 0.95 and a gradient norm limit of one.

Evaluation uses 128 independently generated streams for each paired condition. Familiar layouts draw the same offsets. Unseen layouts draw from {1, 3}. The shared-vocabulary challenge additionally maps the reply and filler IDs into the key alphabet. The near-key challenge changes exactly one random token of a competing key and ensures the two reply sets are disjoint. The latter two challenges both use unseen source offsets. Query slots and answer alignment remain fixed.

For each stream the primary key and an unused alternative binding are available in the same prefix. A second prompt replaces just the last eight visible tokens with the alternate key. In the near-key challenge, only one of these eight tokens changes. The two-page control holds the underlying source pages constant when switching prompts. It explicitly supplies those page IDs in both orders. Its strict paired score requires correct four-token replies for both keys in both orders. The control isolates reading given the relevant pages. Only live scores measure the complete system.

## Results from seed 740

All numbers below are exact four-token replies out of 128. Both original and alternate keys retrieved their required page first on every live example for all three models. Disabling the copy mixture gave zero exact replies across these conditions.

| Reader | Layout | Live | Reverse live pair | Alternate key live | Both keys in both fixed orders |
|---|---|---:|---:|---:|---:|
| Original | Familiar | 128 | 0 | 128 | 0 |
| Original | Unseen | 0 | 0 | 0 | 0 |
| Original | Shared vocabulary | 0 | 0 | 0 | 0 |
| Original | Near key | 0 | 0 | 0 | 0 |
| Random rank at training | Familiar | 102 | 115 | 96 | 0 |
| Random rank at training | Unseen | 0 | 0 | 0 | 0 |
| Random rank at training | Shared vocabulary | 0 | 0 | 0 | 0 |
| Random rank at training | Near key | 0 | 0 | 0 | 0 |
| Content | Familiar | 128 | 128 | 128 | 128 |
| Content | Unseen | 128 | 128 | 128 | 128 |
| Content | Shared vocabulary | 128 | 128 | 128 | 128 |
| Content | Near key | 127 | 127 | 127 | 126 |

On familiar layouts the original reader returned exactly the reply of the first forced page, regardless of which key was supplied. Randomized training order helped when swapping the live pair but failed the strict two-key control. Both existing readers completely failed to generate the four-token reply at unseen source positions. Their first-token losses were 8.106 and 9.761 at unseen positions. The content reader reduced that figure to 0.00275. Near-key first-token loss rose to 0.338 despite 128/128 correct first tokens. These outputs are not calibrated confidence estimates.

Full aggregates for the [original model](evidence/original_740.json), [randomized rank](evidence/random_rank_740.json) and [content reader](evidence/content_740.json) include each fixed page order and prompt, first-token cross entropy and per-token accuracy.

## Independent replica and prompt shift failure

A fresh content model at initialization seed 741 used disjoint generated training, corruption and evaluation streams. The generator seed offset was 10,000. Exact replies for the primary key, its alternate and both fixed source orders all reached 128/128 on familiar layouts, unseen layouts and shared vocabulary. Near-key exact counts were 127/128 live, 127/128 reversed, 126/128 alternate and 125/128 for both keys in both orders. The [replica aggregate](evidence/content_741.json) also retains a separate failure.

On unseen source offsets, rotate the last visible 16-token page to move the query earlier by one to four tokens. The same eight-token key remains contiguous. The same filler now separates it from the end of the visible prefix. No prior binding changes.

| Tokens following the query | Required page first | Live exact | Forced first exact | Forced second exact |
|---:|---:|---:|---:|---:|
| 0 | 128 | 128 | 128 | 128 |
| 1 | 128 | 0 | 0 | 0 |
| 2 | 128 | 0 | 0 | 0 |
| 3 | 128 | 0 | 0 | 0 |
| 4 | 128 | 0 | 0 | 0 |

**The reader learned the prompt boundary.** It handles varied source offsets and page order in this task while failing every shifted query. Only four of the 32 answer filters receive a gradient under this objective. The other 28 remain zero. A frozen diagnostic could use the learned comparison filters across tokenizer vocabularies and model widths because they take only token equality as input. The hidden-state gate belongs to the original model. Do not extrapolate these synthetic findings to general answer positions, natural text or long-context quality.

## Reproduction

Use the [single-thread CPU environment](../README.md). No corpus, evaluation files, teacher or historical checkpoint are read. Each output must use a new filename. The optional kernel export contains the learned comparison weights and provenance only.

```bash
for arm in original random_rank content
do
  python experiments/icml2027/architecture/tests/content_probe.py --variant "$arm" --out "${arm}_740.json"
done
python experiments/icml2027/architecture/tests/content_probe.py --variant content --replica --seed 741 --out content_741.json --kernel-output kernel.json
python -m pytest -q experiments/icml2027/architecture/tests/test_content_probe.py
```
