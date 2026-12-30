# Freeze the benchmark checkpoint roster

Use `benchmark_review.lineage.derive` before preparing either a [long](README.md) or [short](../short_review/README.md) benchmark panel. The custodian needs the registered public benchmark intent, the public confirmation or transfer proposal, its nomination or transfer handoff and two independently approved private records. Keep the original approvals and the resulting checkpoint pin outside the benchmark packet.

## Training review

The training reviewer authenticates the actual saved weights, stage histories, cumulative costs and first registered crossings. Record `expected_training = digest(training)` using `evaluation.long_context.digest`. The training object has three fields.

* `upstream` equals the public proposal digest in the registered intent.
* `records[basis][str(seed)][role]` contains the training receipt alone. Supply both `positions` and `gpu_hours` for the nominated `candidate` and `control`. Use seeds 42, 43 and 44 for confirmation or seed 45 for transfer. Export exactly the receipt fields in [FIELDS](lineage.py). Exclude benchmark and confirmation cases, prompts, predictions and score records.
* `histories[str(seed)]` is the existing [confirmation training history](../confirmation/README.md), with the candidate and control development chains and authenticated `crossing` receipt. The helper recomputes the development gates and training profiles, checks the 10B endpoints and matches the crossing receipts to the registered clock, exposure bands and checkpoint identities. Transfer requires both cost points to reach the 524K stage.

## Role templates

An independent reviewer records `expected_templates = digest(templates)`. Copy `upstream`, `basis` and `track` from the registration and supply a fourth field `roles`, keyed by decimal seed strings. Each seed contains the following entries.

* `qwen` supplies the independently verified reference snapshot and tokenizer matching this track.
* `candidate` and the registered control name, for example `hybrid`, each start as an empty dictionary. The helper fills their base identities from the selected training records.
* Every additional control starts with a `training` receipt for the selected basis.
* For the post track, add `checkpoint` and `post_training` to each internal entry. The post receipt contains `base_checkpoint`, `protocol`, `data` and `tokens`.

~~~python
from benchmark_review.lineage import derive

bound = derive(
    intent, registered=registered, upstream=upstream, handoff=handoff,
    training=training, expected_training=expected_training,
    templates=templates, expected_templates=expected_templates,
)
~~~

Keep `bound["checkpoints"]` as the independent preflight argument. Use `bound["training_review"]` and `bound["models"]` when constructing the private panel. The review digest is the original training commitment. The checkpoint pin also binds the selected model descriptors. See the [generated examples](tests/test_lineage.py).

The helper checks additional controls for registered identity and budget agreement and checks post receipts against their base checkpoints and shared recipe. The custodian must separately authenticate those controls’ histories, post-training execution, reference bytes, the original crossing decision and sign-off chronology. A saved hour reading may include evaluation after that decision. This helper reads no weights or benchmark exports and grants no evaluation permission.
