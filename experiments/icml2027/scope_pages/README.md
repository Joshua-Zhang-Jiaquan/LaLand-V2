# Two lexical scopes from one read

The companion returns the ordinary ordered page pair and the pair that a freshly built contiguous suffix index would select. Both outputs are absolute `torch.long` page IDs of shape `[batch, blocks, 2]`. Missing pages stay at −1. This describes routing only. Cropping the neural writer or the memory state can change values, predictions and likelihoods even when the page pairs agree.

Use a fresh diagnostics dictionary on an ordinary cycle-four lexical `model.prepare` call. For eight scoring blocks at the end of 131,072 positions, offset 8,176 is the first scoring page and start 4,096 sets the common suffix boundary. Each query sees the additional completed pages up to its own causal cut.

```python
from scope_pages import from_diagnostics, pairs

full, recent = from_diagnostics(diagnostics, offset=8176, start=4096)
# Equivalent when pos already contains the absolute even query positions.
full, recent = pairs(diagnostics["candidates"], pos, start=4096)
```

Use the 62 original [lexical](../architecture/lexical.py) lanes before any intervention. The wrapper checks [ordinary selection](../architecture/routing.py) and the archive length from the native work counters. The tensor interface trusts the source ranking and checks geometry, padding and causal bounds. Neither call reconstructs the underlying index or reads token IDs. Filtering uses the original rank as the ordering key, a two-element selection and a gather of page numbers. This extra work is outside native lexical counters.

## Why filtering is exact

For query page position p, page p−1 supplies the keys. Each unigram or hashed bigram bucket contributes its two newest **distinct** pages strictly before p−1. A suffix beginning at *a* removes only older entries. Taking the newest two then filtering at *a* therefore returns the same pages as filtering the history first then taking two. This holds per bucket even for collisions and repeated keys. Union and deduplication preserve that equality.

The native reranker already compared exact token and adjacent-pair matches for every surviving page. Their scores are invariant to the crop. Subtracting *a* from every page index preserves recency ties. Thus every positive suffix hit remains in the full native ranking in exactly the desired order.

Native lookup fills a missing slot with p−2, or p−3 when p−2 is already first. A filled lane can survive filtering only at the end of the real hits. If its sole preceding hit is too old, the filled lane is p−2, the required first fallback. Completing the filtered pair by the same rule gives the cropped result, including zero or one eligible page. Entries below *a* remain excluded. This proof requires a contiguous suffix and complete ranked lanes. A shortlist of 16 can discard both suffix winners, as the generated counterexample demonstrates.

## Checks

Run from `experiments/icml2027` on one CPU thread.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s scope_pages/tests -v
```

The tests rebuild native indices from cropped generated IDs, covering segmented and read-only queries, empty histories, repeated postings, hash collisions, ties across the boundary, fallback and future mutation. The 131,072-position check uses only synthetic integer pages. A separate short F2 fixture exercises model diagnostics while forbidding another lookup, rerank or archive fetch.
