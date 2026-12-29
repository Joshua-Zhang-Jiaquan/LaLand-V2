# Frozen content reader

This is a post hoc diagnostic. The package contains no trainer, route policy or checkpoint mutation. The [source probe](../architecture/tests/CONTENT.md) used only synthetic 512-token sequences. The [kernel](kernel.json) holds 8,192 FP32 comparison weights trained at initialization seed 741 on independent generator streams. Its SHA-256 is `a4d4de9deb0d562858e85f6601e8d508c91e2fcfdf94d49b556762789f6f29e7`. The module verifies the digest before use.

## Scope

The input is the last completed 16-token page of the query and the two older pages already selected by the checkpoint. The reader compares token IDs for equality. A shared causal convolution assigns a score to each historical token for each destination slot. The two pages are independent convolution inputs. There is no task type, key length, evidence label, forced pair, reply offset or answer argument.

The input representation supports different vocabularies and hidden widths. This is a structural property. It gives no accuracy guarantee. The learned filters are specific to the synthetic distribution. In particular, moving a synthetic query one token earlier caused 0/128 exact replies despite perfect first-page coverage. Only four of the 32 destination filters received a gradient. Scores without discrimination, including all 28 untrained filters, abstain. Generalization to natural text, other offsets and long contexts remains unverified.

## Evaluate a selected pair

From the repository root, use the [architecture environment](../architecture/README.md). For a batch of complete clean prefixes `prefix` with shape `[B,N]`, `N` divisible by 32, pass the checkpoint's actual two absolute page IDs `pages` of shape `[B,2]`. Use -1 for missing pages.

```python
import content_reader

reader = content_reader.FrozenReader().to(device=prefix.device)
address = reader.from_prefix(prefix, pages)
token_ids, conditional_mass = address.top()
```

The returned arrays have shape `[B,32]`. Empty or flat scores produce -1 and zero. Duplicate IDs share probability mass. These are conditional pointer predictions. They omit the vocabulary model and its gate. If using an existing prepared bank, the tensor API accepts visible IDs `[...,16]`, selected IDs `[...,2,16]` and a matching boolean validity mask.

## Keep the checkpoint's vocabulary and gate

For an eval-mode copy-enabled research model with a matching committed history, reuse the same `state`, prefix, greedy setting and seed in both calls.

```python
baseline = model.predict(state, seed=42)
intervention = content_reader.predict(model, reader, state, seed=42)
```

The intervention recomputes the same live route on the unchanged history. It replaces the conditional pointer only where the learned weights give different scores on the valid addresses. All other slots retain the complete original mixture. The original gate is recomputed from the decoder hidden state. Later reveals may change indirectly after an earlier token changes. Compare causal language scores under the identical clean prefix to isolate the direct effect. Supplying `diagnostics={"no_copy": True}` disables the pointer on both paths.

The tensor scorer `score_slots(model, h, bank, selection, address)` reuses the existing prepared bank and supports the same selection interface as the checkpoint. The address must be bound to this bank's token IDs and validity mask. Direct intervention costs 512 token comparisons and 262,144 convolution multiply-accumulates per prepared block, plus normalization and duplicate grouping. The reader has no trainable parameters. The gate and vocabulary projection remain checkpoint operations.

## Synthetic verification

```bash
python -m pytest -q experiments/icml2027/content_reader/tests/test_frozen.py
```

The tests verify duplicate pooling, empty support, high-ID relabeling, page reversal, immunity to all other historical pages, gate preservation, unchanged checkpoint weights, disabled paths, partial generation and both decoder families at twice the training hidden width.
