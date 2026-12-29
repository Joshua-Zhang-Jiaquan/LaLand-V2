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

## Independent CPU BF16 generation

We replayed the frozen S17 checkpoint on the CPU with the original and protected choices paired within one process. The [verified aggregate](conditional-cpu.json) covers 512 linked questions and four variants of 40 single-key questions. The [replay instructions](../../../experiments/icml2027/analysis_dev/README.md) keep raw scores and page indices private. The logged receipt digest was `99df99b1db765919a7b619587d22bd2dcffd1ac121527fbd1202b532c1e57dba`. A separate process verified both digests and reconstructed the prefix decisions and aggregate.

| Metric | Direct | Protected | Protected − direct, paired 95% interval |
|---|---:|---:|---:|
| Complete evidence | 359/512 | 478/512 | +23.24 pp [22.27, 24.22] |
| Causal answer NLL | 3.0218 | 2.4838 | −0.5380 [−0.7608, −0.3568] |
| First token correct | 325/512 | 321/512 | −0.78 pp [−2.15, 0.59] |
| Exact generation | 235/512 | 210/512 | −4.88 pp [−6.64, −3.71] |
| Span exact | 122/128 | 97/128 | |
| Latest value exact | 113/128 | 113/128 | |
| Related keys or arithmetic exact | 0/256 | 0/256 | |

The protected pair changed 85 decoded answers, gained zero correct answers and lost 25. Every loss was a span with the correct reply page still ranked first. None of the newly complete 119 related pairs yielded an exact answer. The new companion can affect generation even when the first page is unchanged. Both methods recovered 4/40 original single keys and 0/40 after evidence removal. Unrelated-key successes fell from two to one. Paired resampling uses a shared draw across outcomes, so the coverage interval differs slightly from the earlier standalone resample.

The CPU and H100 evaluators use different kernels and random number streams. We never subtract a CPU score from a GPU score. This CPU result argues for retaining direct lookup while testing the reader's handling of competing pages. The registered S17 route and all recurrent runs remain unchanged.
