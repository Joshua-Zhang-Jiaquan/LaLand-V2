# Can the reader use the retrieved pages?

These exploratory 16K checks use the original seed 42 checkpoints at 512 updates. The [route selection](anchor.json) preceded this analysis. It stays fixed. The training stream, 32 linked development documents and 40 single-key probes are separate. Confirmation and test are sealed.

## H100 interventions

The [independently replayed scores](route-posthoc.json) cover the same 512 linked answers in each row. Live and forced losses are causal answer NLL in nats per token. Forced routing supplies the labeled evidence and recomputes exclusion. Disabling the copy head preserves the live read and forces vocabulary-only generation.

| Checkpoint | All required pages live | Live NLL | Forced NLL | Live exact | Forced exact | Copy off exact |
|---|---:|---:|---:|---:|---:|---:|
| S08 exhaustive | 2 | 6.8914 | 5.2275 | 0 | 0 | 0 |
| S14 indexed | 5 | 6.7480 | 5.0378 | 0 | 0 | 0 |
| S17 lexical | 359 | 3.0222 | 2.2615 | 235 | 220 | 0 |

For S17 the forced route reduced NLL by 0.7607 [0.5211, 1.0275] and reduced exact generation by 2.93 percentage points [0.78, 5.27]. Span answers went from 122 to 126 correct and updates from 113 to 94, each out of 128. Arithmetic and related-key recovery remained zero under both policies. Deliberately wrong pages also yielded zero exact answers. Ordering, the other selected page and the learned reader can matter even when evidence is present. These comparisons cannot identify a single causal mechanism.

On the 40 single-key probes, shifting the record one to four tokens inside its page preserved all 40 first-rank hits for S17. Exact generation dropped from 4 to 0 and causal answer NLL increased from 4.5263 to 5.7540. With the fixed companion, forcing evidence first or second yielded 5 or 2 exact answers at the original position and zero at shifted positions. This is a position sensitivity warning. The original 1/20 English and 3/20 Chinese net counts still fail the English promotion threshold.

## Protecting the first lexical page

The [training-only replay](../../../experiments/icml2027/bridge_probe/CONDITIONAL.md) motivated the [fixed dual search](../../../experiments/icml2027/bridge_probe/conditional.py). It retains the highest-ranked lexical page and swaps the second page only if the candidate chain passes a content test. The [coverage replay](conditional-coverage.json) validates the reference selection against the H100 record before comparing page sets.

| Linked task | Queries | Lexical complete | Protected complete |
|---|---:|---:|---:|
| Arithmetic | 128 | 114 | 114 |
| Related keys | 128 | 0 | 119 |
| Span | 128 | 124 | 124 |
| Latest value | 128 | 121 | 121 |
| All | 512 | 359 | 478 |

Of 164 changed pairs, 119 gained complete coverage and none lost it. The difference was +23.24 percentage points [22.46, 24.22]. Stale-first remained 20/128 on updates and both methods found 40/40 single keys. These figures measure page selection. Generation requires a separate paired comparison. The CPU dual index and archive use 10 MiB per stream at capacity versus 8 MiB for direct lookup, excluding model weights, K/V and activations. Lookup adds a second search. We have no end-to-end dual training throughput estimate.

Intervals use 10,000 paired document resamples stratified by language and task. They exclude seed uncertainty. See the [route protocol](../../../experiments/icml2027/evaluation/ROUTE_AUDIT.md) and [replay commands](../../../experiments/icml2027/analysis_dev/README.md). The [preflight](preflight.json) covers 32 training recipes in addition to six objective screens. It verifies a detached, finite teacher with immutable first-block targets when the synthetic second block changes. This checks the training target path only.
