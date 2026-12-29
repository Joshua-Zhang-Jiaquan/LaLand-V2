# Can nearby page products be reused without subtracting selected writes?

This is an isolated CPU experiment on generated tensors and page indices. It leaves the [earlier positive background](../positive_online/README.md), training, objectives and experiment roster unchanged. There is no trained checkpoint, data split, GPU, deployment approval or standalone long-context test.

## Question

A positive background can omit selected pages without subtracting their surviving masses. The original implementation recomputes local keys and values for each clipped prefix. A small number of visible chunks can recur across a cut. Uniformly scattered older nominations often hit different chunks, so a speedup from repeated far addresses might be misleading.

Keep the same immutable summary trees, append behavior, exact lanes and chronological order. Compare the existing per-query method against two CPU implementations. Both compile tiles of at most 32 requests within one row and snapshot. They deduplicate identical local contractions and group by visible length and number of retained pages. A fixed rule decides which arithmetic a query uses independently of later queries.

1. **Batch** directly contracts retained tokens for each distinct local request.
2. **Factor** computes the page matrices once for the union of retained pages in each query's last visible chunk within a tile. It gathers just the retained matrices per query and weights them by their own gate and suffix of subsequent forget factors. Older chunks retain the direct method. No product is divided by a gate. An omitted write leaves its forget factor active.

Both paths reuse the original append and exact K/V access. The custom backward recomputes the group on demand for first gradients. Empty programs retain the original derivative connection to unused cuts. Precomputing a page for a later query must never introduce it into an earlier query's state.

## Evidence order

The index counts and small generated unit checks precede formal timing. Keep all scenarios, including slowdowns and failures.

* [Arithmetic](arithmetic.json) counts only local projection and accumulation terms per feature and value coordinate for 32,768 indices of 16 tokens each. No sequence at this length is instantiated. A direct retained page costs 16 token terms. The factor path charges 16 per unique projected page plus one weighted term per use. It leaves out gathers, summary transitions, gate products, dispatch, local gradient operations and exact reads. The original [inventory](../positive_online/cost.json) independently specifies eight of the twelve counts. Uniform draws use seed 44117. The nearest pattern takes the last three pages. The repeated pattern takes the last page plus the two earliest eligible pages.
* [Explicit reference](tests/test_oracle.py) independently expands the FP64 suffix sums and gradients, including valid zero gates, overlapping queries and isolated branches. [Stress](stress.py) uses the original 47 single-query fixtures and the FP64 omission target. It first requires exact reproduction of the prior online aggregates. Inspect feature and query signs, relative mass and gradient errors and absolute mixed-read errors. The initial reference bounds for the candidate are zero nonpositive masses, relative mass below 5e−6, K/V gradient relative L2 below 5e−6 and mixed-read absolute error below 1e−6. Keep the full per-policy results.
* [Timing](benchmark.py) uses 64 and 256 pages, one 64-wide head, chunks of 16, cuts of 8 and 64 pages, additive and doubly gated memory, and the same three patterns. This gives 24 paired cases. Compare the native surviving subtraction, original positive prefix, batch and factor using all four implementations in each of eight cyclic timing rotations. Use medians of per-process CPU milliseconds, including append, bank construction, exact outputs, a generated scalar objective and its first backward. Report ratios to the original positive prefix and the native method. Neither routing nor a whole model is timed. Repeat the entire benchmark in a separate process. Preserve both passes.
* All exact outputs, validity and token counts must agree. Both candidates must keep state and input gradient relative L2 within 3e−5 of the existing positive implementation on the timing cohort, and must never produce a negative mass there. Test the smallest representatives before the full measurement. Describe saved tensor storage separately using weak references in an untimed pass. Live storage shared with inputs and outputs is excluded. This metric does not estimate peak workspace, allocator reserves or H100 memory.

There is no speed claim if only arithmetic falls. A CPU gain confined to repeated layouts cannot establish a general improvement. An end-to-end candidate would still need the full-state planning computation, accelerator qualification, training gradients, replay, memory, time and language evidence.
