# Can one selected pair support a second lookup by content?

**Synthetic mechanism diagnostic outside the 38-arm screen.** The learned address reader recovers two-hop replies and follows the newest matching record when both relevant pages are supplied. It still copies plausible wrong values when an intermediate link is missing. These experiments measure conditional addressing on artificial records. They do not measure retrieval, model generation, language loss, arithmetic or H100 performance. No training packet, model checkpoint or development panel was used.

## A single prefix read

[The implementation](reader.py) receives the last clean 16-token page and two earlier 16-token pages. A caller can gather them once with `read_prefix(prefix, selected)`. A missing page uses −1. Positions supply only the relative order of the two pages after bounds checking. The reader never consults the rest of the archive. The input has no target, task name, key span, grammar symbols, answer offset or hidden state. All token comparisons are equality tests.

1. Build a visible-to-source match matrix for each page. At every historical position take the largest contiguous diagonal match ending there. A learned positive scale and a learned bias for the newer page turn the scores into a soft distribution over all 32 source positions.
2. Transport that distribution through a learned kernel on relative within-page displacement. Use the resulting soft weights to count matching runs between the two already loaded pages. A learned scalar mixture combines the direct and transferred address distributions. Gradients from a final answer can reach the first pass through the transfer. This step performs no new retrieval and makes no writes.
3. Each destination has a learned distribution over all 31 signed displacements from an aligned source. Shift the soft address mass accordingly. Out-of-page mass goes to fallback. A learned confidence term also gates copying. Exactly flat, untrained filters abstain at evaluation. No relative displacement is selected in advance.
4. Sum probabilities for repeated token IDs before scoring. The diagnostic emits an ID only if it beats fallback and has a unique winning identity. A fallback is recorded as −1. Training uses the negative log of pooled correct-token mass for answerable positions and of fallback mass for absent replies. Only this loss sees answer identities. Gradients stop at discrete ID equality and page selection.

### Work per prepared block

The two-pass reader uses 1,030 FP32 parameters (4,120 bytes). It performs 512 visible-to-history and 256 cross-page ID comparisons. Both directions reuse the cross-page matrix. The two diagonal scans each have 16 sequential steps with 32 scalar lanes. Soft transport uses 512 multiply-accumulates and all 32 destination projections use 16,384 more. The prior convolution uses 262,144 multiply-accumulates. These counts exclude normalization, nonlinearities, reductions, duplicate pooling and memory traffic. A dense duplicate pool adds 32,768 multiply-accumulates to the diagnostic argmax. The Python scan has sequential overhead.

The expanded emission kernel occupies 32 KiB shared across rows. Each output has 1,024 FP32 address probabilities. There is no additional persistent archive beyond the caller's two selected pages and the visible page. The raw committed IDs must already be available. Work after selection is independent of context length. A synthetic 524,288-position test verifies indexing of a supplied distant pair only.

## Matched experiment

[The generator](fixtures.py) draws one visible page and two source pages independently of the model. Every field uses the same ID alphabet. It builds direct records, nearly identical competing keys, newer replacements, indirect chains, and missing-key queries in a 2:2:1:3:2 mixture. Primary keys have 5–8 symbols, intermediate keys have 4–6 and supervised replies have four. Page order is randomized independently of chronology. Record and prompt starts are sampled at even offsets for training. Evaluation uses odd offsets where possible and a disjoint vocabulary. Additional interventions use the same underlying inputs and change a single factor.

[The training script](probe.py) uses 400 AdamW updates on 32 fresh examples per update, 12,800 examples per run, gradient norm limit 1, betas (0.9, 0.95) and zero weight decay. Three runs use different data streams starting at 60200, 62200 and 64200. The learned scalars and kernels have fixed initial values. Every fitted alternative sees the same ordered examples within a run. The primary learning rate is 0.04. The 8,192-weight convolution is retrained with the same relative-age information, an abstention gate and the same supervision at both 0.04 and the earlier 0.003. The [original frozen reader](../content_reader/README.md) retains its own scoring and flat-filter abstention.

### Exact replies or correct abstentions per 768

Counts pool three independently generated sets of 256 rows. Each trial requires the complete reply. Missing-key rows require fallback on all four positions. The shifted sweep requires success on all five shifts in both page orders. The paired rows also require both variants of the prompt or source and both page orders.

| Synthetic condition | Frozen 741 | Refit conv 0.003 | Refit conv 0.04 | One-pass refit | Two-pass | Two-pass with transfer disabled |
|---|---:|---:|---:|---:|---:|---:|
| Direct, unseen offsets | 57 | 540 | 563 | 768 | 768 | 768 |
| Original eight-token query at boundary | 768 | 764 | 760 | 768 | 768 | 768 |
| Same query shifted 0–4 positions, all | 0 | 114 | 0 | 768 | 768 | 768 |
| Near-key switch, paired | 72 | 362 | 262 | 724 | 767 | 767 |
| Update with chronology flipped, paired | 0 | 491 | 559 | 256 | 768 | 768 |
| Chain with changed payload, paired | 0 | 0 | 0 | 0 | 768 | 0 |
| Two chains with near-key switch, paired | 0 | 0 | 0 | 0 | 768 | 0 |
| Chain using 32 IDs including filler | 4 | 0 | 8 | 0 | 737 | 0 |
| Absent key | 190 | 759 | 591 | 768 | 768 | 768 |
| Absent key with a one-token near match | 0 | 105 | 40 | 444 | 206 | 206 |
| Absent second link | 0 | 109 | 195 | 0 | 0 | 0 |

The original frozen filter recovered all boundary queries and none of the shifted queries. The retrained convolution still depends strongly on prompt offsets. The 1,030-weight reader also recovered 768/768 each with a shared query/link fragment, a competing query fragment, repeated payload IDs and unseen key lengths. Removing the relative-age term at inference reduced exact updates to 0/768. Removing transfer reduced chains to 0/768 with identical weights. Refitting the direct model was unstable on updates across streams (0, 0 and 256). Reversing the physical pair while retaining chronology produced zero maximum address difference after undoing the permutation.

**Limits.** The two-pass reader scored 0/768 with a previously unseen separator, reversed key and value order, or a missing intermediate link. For an intentionally ambiguous pair, the identical visible IDs admit both a direct reply and an indirect reply. The reader chose the indirect reply in all 768 cases. A deterministic reader of those IDs cannot satisfy both interpretations. Actual text may require the decoder's semantic context and a calibrated copy gate.

**Compactness tradeoff.** A 69-weight ablation uses one shared displacement kernel and assumes monotone emission. It solved 768/768 six-token replies beyond the four trained destinations, while the independent filters abstained outside the trained slots. The small model also proposed additional IDs after the four supervised positions on 701/768 ordinary chains and 664/768 updates. The independent filters had zero such spill. Even a high conditional exact score leaves unanswered how often a language model should use the pointer.

Main receipts are [replica 0](evidence/cpu_0.json), [replica 1](evidence/cpu_1.json) and [replica 2](evidence/cpu_2.json). They include every paired condition, training loss samples, parameter fingerprints, stale replies and fallback counts. NLL in these receipts floors probabilities at 1e−12 for reporting.

## Exploratory abstention follow-up

After observing near-miss failures, [a second experiment](confidence.py) used fresh matched streams. It independently varied two choices. The first replaces half the missing-key training cases with near misses. The second adds one learned confidence coefficient for the difference between the most matching symbols on a diagonal and the longest contiguous match. Both features use only existing equality matrices.

| Correct per 768 | Base | Extra feature | Hard negatives | Both |
|---|---:|---:|---:|---:|
| Near-miss abstentions | 199 | 207 | 457 | 518 |
| Ordinary chain | 768 | 768 | 768 | 766 |
| Two competing chains | 768 | 768 | 0 | 768 |
| Small alphabet chain | 744 | 744 | 744 | 671 |
| Missing-link abstentions | 0 | 0 | 0 | 0 |

Additional negative examples alone made the model reject short competing bindings. The extra coefficient helped recover those chains, while reducing accuracy under frequent incidental overlaps. This is an exploratory tradeoff. There is no selection or training recommendation from these counts.

Follow-up receipts are [replica 0](evidence/confidence_0.json), [replica 1](evidence/confidence_1.json) and [replica 2](evidence/confidence_2.json).

## Reproduction

The first synthetic replica's [weights](evidence/relay_0.json) are stored for CPU replay. `chain_pointer.receipts.synthetic_reader()` verifies the parameter fingerprint and returns the frozen standalone module. No checkpoint or model code is modified. Training and tests require PyTorch and NumPy. The historical baseline uses the adjacent repository's verified frozen kernel.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/icml2027"
python -m pytest -q -p no:cacheprovider experiments/icml2027/chain_pointer/tests
out=$(mktemp -d)
python -m chain_pointer.probe --replica 0 --out "$out/cpu_0.json" --weights "$out/relay_0.json"
for i in 1 2
do
  python -m chain_pointer.probe --replica "$i" --out "$out/cpu_$i.json"
done
for i in 0 1 2
do
  python -m chain_pointer.confidence --replica "$i" --out "$out/confidence_$i.json"
done
```

The 21 CPU tests include central finite differences in a random direction for every parameter tensor, an independent scalar alignment reference, duplicate pooling, missing pages, strict prefix bounds, order and ID relabeling, training smoke tests and frozen replay. The primary and follow-up numerical reports for replica 0 were independently regenerated and matched.
