# Candidate overlap diagnostic

The strong missing rival in the [public layout diagnosis](../layout_diagnosis/README.md) motivated this exploratory rule. The rival and the final visible page share many filler IDs. Is a *proposed continuation* itself mostly repeating the visible page? The previous [learned confidence rule](../selective_copy/README.md) used aggregate alignment and confidence statistics on a different reader. Here the test uses the IDs of the proposed reply and the visible IDs only.

Before scoring, fix these rules, examples and contrasts. No outcome is used to tune a threshold, choose an arm or change the original roster.

- Preserve the public [synthetic Relay](../chain_pointer/reader.py) and its learned fallback. The unmodified arm can partially commit. The complete-only control rejects partial answers. The primary veto also rejects complete proposals when a strict majority of the proposed slots already occur on the visible page. Exactly half passes. The conservative ablation rejects any visible reuse.
- Score the old synthetic layout panel as an explanatory check. Apply the public protected lookup and the public synthetic Relay. Compare first-page and both-page support. Hold the support fixed across the veto. No private selector or fitting data is used. Give the existing paired family bootstrap for both-page guarded versus unmodified. No independent validation claim is possible on this panel.
- Fresh probes use three seeds and 128 independent rows per seed and condition. Supplied pairs isolate the reader. Include direct, near, revised, stale-first, indirect, absent near-key, absent second link, competing chains and small vocabulary. Swap only chronology on the revised, stale-first and indirect examples. The gold label follows the newly latest record only on revisions. Reversing the pair together with its positions is an order control. Also suppress the public reader's age term as an independent intervention.
- Generate ten additional conditions as matched pairs. In each, the visible page contains a sequence K followed by t. The memory binds K to V, and V does not start with t. Asking for K has an answer, asking for K followed by t has none. No observed boundary distinguishes the requests. Sweep how many of the four legitimate answer IDs occur elsewhere on the visible page. Reuse is a generator control. The rule receives neither its value nor the answer boundary. Compare decisions on identical inputs and report both sides, including cases in which the frozen reader would have been incorrect.
- Count complete correct, complete incorrect, partial and fully abstained proposals, obsolete values, discarded correct and prevented incorrect commitments. Report paired pointwise intervals for changes in complete correct and incorrect counts as fractions over fresh rows. The old panel clusters all layouts within a family. Do not pool the contradictory pairs as independent data. No task grammar, special key length, extra page lookup, language model, generation, language scoring or training is part of this check.

Frozen file digests use SHA-256.

| Definition | Digest |
|---|---|
| Rule implementation | `981042ca9e1fd8e48f727e586cfead79dc38a64334fdc582b16f6b5f39e9a457` |
| Fresh fixtures | `ea9ddb52a19d66b6251762cdad2c7dc4424eeb0265c2dba2bb5875e52834c542` |
| Public reader state | `f69e04757b7048410284c1005464015f5a69ca928ac96f4e8c8aecec9b662e7b` |
| Existing layout manifest | `a8fdf05e06108bae193ae74a1df4ed57bb6de6ff813fbbcd19fe63c6efdb38e0` |
