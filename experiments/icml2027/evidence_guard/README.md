# Can the proposed answer expose a missing rival?

**Keep this as an address diagnostic.** A simple check stopped all 720 false four-ID proposals on one public synthetic layout. On fresh supplied pairs it still accepted 266 of 384 missing near-key trials and all 384 missing second links. When valid replies repeated visible symbols, it discarded correct answers. These data give no basis for enabling it during training or decoding.

[The design](DESIGN.md) and synthetic generator were frozen before scoring. The design SHA-256 is `7028e8a91179e6f36791ac14658d063063fa9efdd6df7c0b98ac90cc52800fa2`. The earlier [layout diagnosis](../layout_diagnosis/README.md) motivated the hypothesis, so its panel is a post hoc check. [The full CPU receipt](evidence/cpu.json) uses only the public synthetic [Relay reader](../chain_pointer/README.md), its public [weights](../chain_pointer/evidence/relay_0.json), the public [protected search](../bridge_probe/conditional.py) and synthetic inputs. No private selector, trained language model, corpus, private development data or confirmation cases participated. This experiment sits outside the registered screens.

## Rule and cost

Let the reader pool its addresses by ID and propose one ID per trained destination. Reject a partial proposal. For a complete proposal, count the destination slots whose winning ID occurs anywhere on the latest committed page. Abstain on the entire proposal when more than half of these slots repeat visible IDs. Exactly half passes. The [implementation](gate.py) takes no key length, target, task, page age, token type or record offset. It tests equality and counts repetitions per output slot. The earlier [confidence experiment](../selective_copy/README.md) fits several aggregate features on a different reader. This rule has no fitted weights or calibration step.

At four proposed slots and 16 visible IDs, the rule needs 64 ID comparisons plus reductions once winning IDs exist. It makes no new retrieval or archive write. An accepted proposal preserves the original address distribution. On rejection every slot returns its address mass to the vocabulary fallback. The accounting excludes the reader's own duplicate pooling and argmax. No accelerator latency was measured.

## Old layout panel

The same protected route supplies both pages before and after the veto. Every positive trial has complete routed support. The raw reader has no partial answers on this panel. The more conservative ablation that rejects *any* visible reuse has the same counts here.

| Condition, 720 trials each | Raw exact | Veto exact | Veto abstained | Veto wrong complete |
|---|---:|---:|---:|---:|
| Direct | 720 | 720 | 0 | 0 |
| Indirect | 720 | 720 | 0 | 0 |
| Revised | 720 | 720 | 0 | 0 |
| Strong rival | 640 | 640 | 80 | 0 |
| Stale first | 688 | 688 | 0 | 32 |
| Absent | — | — | 720 | 0 |
| Absent with strong rival | — | — | 720 | 0 |

The last row had 720 wrong complete proposals before the veto. Each of 16 independent families changed from committing to abstaining at all 45 layouts. The pointwise paired family-bootstrap change in unsupported commitments was −100 percentage points [−100, −100] over 10,000 draws. The degenerate interval reflects identical behavior in these 16 families. It offers no bound on transfer to other generators. The first-page-only control still scores zero indirect answers. An abstention cannot recover a missing page.

## Fresh synthetic pairs

The [fresh examples](fixtures.py) use three separate seeds and 128 examples per seed per condition. The experiment supplies the pair directly to isolate conditional addressing. The complete-only control drops any partial proposal. For each rule the table reports complete correct / complete wrong out of 384. The remaining trials abstain. Stale proposals count as wrong.

| Condition | Complete only | Majority veto | Reject any visible reuse |
|---|---:|---:|---:|
| Direct | 384 / 0 | 384 / 0 | 383 / 0 |
| Competing near key | 384 / 0 | 384 / 0 | 382 / 0 |
| Ordinary revision | 384 / 0 | 384 / 0 | 381 / 0 |
| Stale first with one extra match | 0 / 384 | 0 / 384 | 0 / 384 |
| Indirect | 384 / 0 | 384 / 0 | 378 / 0 |
| Competing chains | 384 / 0 | 384 / 0 | 383 / 0 |
| Absent near key | 0 / 273 | 0 / 266 | 0 / 181 |
| Absent second link | 0 / 384 | 0 / 384 | 0 / 382 |
| Direct, 24-symbol alphabet | 366 / 13 | 329 / 11 | 67 / 1 |

For absent near keys the majority veto reduced complete errors by 1.82 percentage points [0.52, 3.39]. On the small alphabet it reduced correct commitments by 9.64 points [6.77, 12.76] and errors by 0.52 points [0, 1.30]. The raw reader also issued five partial replies on the small alphabet. The receipt retains these separately. Intervals use 10,000 shared paired draws of rows within each condition. They are pointwise descriptive intervals. Do not aggregate matched variants as independent samples.

**Chronology.** Swapping only page timestamps changed all 384 ordinary revision decisions, all correctly, and changed zero indirect answers. When the stale record matched one extra visible symbol adjacent to the key, the reader chose that longer match every time. After time reversal the same record became correct. Suppressing the public reader's age term lost all ordinary revisions, while all 384 indirect trials stayed correct. This is different from removing the private support selector's chronology bit. Reversing page order together with timestamps changed zero raw proposals across the fresh conditions.

**Indistinguishable inputs.** A visible sequence contains K followed by t. The memory has K followed by V, whose first token differs from t. An external request for K has the answer V. A request for K followed by t has no answer. The visible page, retrieved pages and timestamps are identical under the two requirements. The evaluator alone knows the requirement. In each overlap stratum 331 of 384 raw proposals matched V. With zero, one or two visible reply slots the majority rule kept all 331 correct proposals and all 331 matched false proposals. With three or four it rejected both sets. Any deterministic function of this input must choose identically for both requirements. On balanced contradictory pairs even randomized acceptance has expected binary accuracy of one half.

The intervention filters a specific repetition pattern. Correct addressing in the ambiguous setting requires additional information, such as a request boundary or model state that distinguishes the intended lookup. A follow-up could evaluate a signal from the clean prefix on fresh examples with such a cue. A wider language model may still generate an unsupported answer after the pointer abstains. Measure first-slot probability, free generation and language loss separately before considering deployment.

## Reproduction

Use the integrated checkout and a new output path for any new measurement. The stored CPU receipt has SHA-256 `0c5911b831298fc15eaa2d3dacd4a5b8ebf4da8da9e221f8831da7f033a81aee`. Byte replay also checks the recorded software sources and PyTorch version.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m pytest -q -p no:cacheprovider experiments/icml2027/evidence_guard/tests
python -m evidence_guard.replay --verify experiments/icml2027/evidence_guard/evidence/cpu.json
```

The library call `gate.decide(visible, proposed).accepted` produces one Boolean per CPU row. For a trusted existing address-only layout callback, `layout.address_controls(prefix, reading)` returns the unchanged readout and three fixed interventions, preserving page order and masks. It rejects readouts with generation fields. For the public reader, `gate.veto(pair, prediction, gate.active(reader))` returns a masked prediction and a decision. None of these calls changes a selector, model weight or registered score.
