# Synthetic layout transfer

This independent development check asks whether a reader can still use a retrieved answer when page offsets, the query ending or a competing page changes. It consumes **synthetic IDs only**. It cannot open training streams, invoke a scheduler, load checkpoints, change the registered score or inspect the confirmation panel.

## Fixed design

The [manifest](manifest.json) has SHA-256 `a8fdf05e06108bae193ae74a1df4ed57bb6de6ff813fbbcd19fe63c6efdb38e0`. The generator rechecks all family commitments before the first callback. Each commitment covers the ordered prefix bytes and scoring labels. Keep the implementation revision and the separate reader identity alongside a result.

Each of 16 random families supplies one background, a key, its value, an alias, a stale value and a missing-evidence foil. IDs come without replacement from the same 248,070-ID range. Sharing a token is deliberate. Reply pages span 16 depth strata. The distractor or indirect anchor is earlier in half the families and later in the rest. Each independent prefix contains a single query and no earlier gold replies. It has 4,064 tokens, with 32 slots reserved for output.

The experiment fully crosses five source offsets, nine query positions and seven conditions, giving 315 prompts per family and 5,040 per reader. The 12-token source record starts at offsets 0–4 of a 16-token page. Moving it preserves the page's four filler IDs and every record ID. Query shifts 0–8 move the eight-token key left within the final 16-token page, preserving its surrounding eight fillers. In the indirect case the full 16-token anchor stays fixed and only the reply record moves.

| Condition | Visible evidence | Diagnostic |
| --- | --- | --- |
| `direct` | Key and value plus a weak partial-key companion | Aligned copying and position sensitivity |
| `rival` | Same reply and a near-key page with extra matching filler | A wrong page can outrank the correct page |
| `revision` | Two complete keys with different values | Only the more recent record is current |
| `stale_first` | Same revision with two matching fillers on the older page | Stale retrieval and stale copying |
| `missing` | Unrelated replacement record with a weak companion | Abstention when no reply is available |
| `missing_rival` | Same replacement and the stronger rival | False copying in the presence of overlap |
| `indirect` | A key-to-alias page and an alias-to-answer page | Complete retrieval requires both pages |

The direct and revision rank manipulations change companion content. The separate reversal intervention swaps the order of a fixed pair and preserves both pages. Report actual ranks in each case. Neither manipulation estimates the full performance of a trained language model.

## Calling the scorer

Choose one CPU thread before importing numerical libraries. The default batch contains 15 prefixes. Each batch starts with fresh, independent prefix state. The library runs no fitting or model discovery.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider experiments/icml2027/layout_transfer/tests
```

For a caller-owned trusted object compatible with [the frozen selector](../chain_dev/mix.py), call

```python
from layout_transfer import evaluate
from layout_transfer.adapters import frozen_addresses

reader = frozen_addresses(existing_frozen, companion=optional_pair_reader)
report = evaluate(reader, baseline="protected_both")
```

Omit `companion` when comparing only the first page, both pages, the selector and reversed order. The optional companion reader must support `no_rank=True`. The adapter makes one incremental index per prefix and obtains the lexical and protected pairs using the same visible IDs. It also checks that every selected prediction equals the appropriate first-only or full-pair output. This is an address audit. A protected lookup can use an additional search and incurs separate costs.

A fully synthetic smoke uses a fixed offset and the public routing algorithm. No selector or learned weights are needed.

```python
from layout_transfer import evaluate
from layout_transfer.adapters import fixed_slot

smoke = evaluate(fixed_slot, baseline="lexical_first")
direct = smoke["methods"]["lexical_first"]["conditions"]["direct"]
assert direct["counts"]["route_complete"] == 720
assert direct["counts"]["address_exact"] == 144
```

### Custom adapters

Pass a trusted, stateless `reader(prefix)` that returns a dictionary of stable method names and [Readout](score.py) objects. Use signed integer arrays except for the active-page mask. Each method independently processes each prefix. No method should infer answers from the published fixture order, earlier calls or other batch members. The callback receives only an immutable little-endian int32 array of shape `[B,4064]`. It receives no per-row positions, task, answer width, key span, target, source labels or routing oracle. This is an interface boundary. The synthetic fixtures are public, so there is no security isolation against a deliberately untrusted callback.

| Field | Shape | Meaning |
| --- | --- | --- |
| `pages` | B × 2 | Ordered zero-based historical page IDs. The query page is excluded. Use −1 for empty slots. |
| `used` | B × 2 | Optional boolean mask after support selection. Defaults to every valid page. |
| `address` | B × 4 | Predicted raw token IDs or −1 for abstention. Each predicted ID must occur on a retained page. |
| `initial` | B | Optional slot-zero argmax before any token reveal |
| `generated` | B × 4 | Optional first four emitted IDs from a completed free decode |

Provide both decoding fields together or omit both. Use matched reveal noise across comparisons and finish generation before consulting any labels. The frozen address adapter omits both. Report ordinary-language interference, causal likelihood and accelerator cost separately.

## Interpretation

The output contains aggregates only. Each condition has 720 observations. Each `by_layout` entry is a five-by-nine **count** matrix with 16 trials per cell, indexed by source offset then query shift. For a present record, the four mutually exclusive statuses are a route miss, discarded required support, incorrect address despite retained support, and a correct address with complete support. A correct ID sequence can occur without complete evidence, particularly on an indirect question if only the reply remains. Its count is reported separately as `correct_without_support`. Conditional rates with empty denominators are unavailable.

In missing cases `full` counts unsupported four-ID commitments, `partial` records partial commitments and `abstain` requires four abstentions. The foil is a deliberately unrelated record. Keep foil copying and generation of a hidden value separate. An address is a pointer's prediction. Report the initial slot-zero argmax, the eventual generated first ID and the complete generated answer as three separate outcomes. `first_changed` records any change in that first ID even if both versions are incorrect.

Within-condition contrasts average each family first, comparing source offsets 1–4 against 0, query shift 1 against 0 and shifts 1–8 against 0. Companion effects and differences from the stated baseline follow the same pairing. Deltas are fractions, with positive values indicating more of the named outcome. A shared set of 10,000 bootstrap draws resamples whole families with replacement using seed 2027. The intervals are pointwise and exploratory. The effective number of independent families is 16. They provide no training-seed uncertainty or evidence of natural-document or >262K ability.
