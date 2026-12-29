# Matched frozen route audit

This additive observer uses the existing development and linked scorers. It accepts research models with exhaustive, indexed or lexical routing, a complete archive and matching training receipts. The lexical variant uses an on-device archive and no supervised router labels. The original training and evaluation source files stay unchanged.

## Frozen worker

For each model use an isolated evaluation copy of its own verified training release. Add only lexical.py, route_position.py and route_replay.py under evaluation. Keep the original source snapshots immutable. Use the same observer files across checkpoints. The existing loader checks the checkpoint receipt, training source, optimizer state, data inventory, parameter shapes and precision. A checkpoint trained under a different release requires its matching release environment.

    export PYTHONPATH=experiments/icml2027:experiments/hl-block200:.
    torchrun --standalone --nproc-per-node=8 --module evaluation.lexical \
      --checkpoint "$CKPT" --data "$DATA" --out "$OUT" \
      --oracle --language --head-off --position

The above is the proposed command for an authorized worker. No job is started by this package on import. Several checkpoints from the same release can follow one checkpoint flag. Each output path must be fresh. Capture the SHA-256 digest of complete.json independently when the worker exits and check that the running marker has cleared.

The observer records both the original evaluator digest and a separate commitment to lexical.py and route_position.py. All ranks must agree. Use the same paired exposure, seed, precision, primary development inputs and auxiliary options. Each numbered directory includes aggregate.json and private rows.json. Keep the full directory private, including all probes and digests, until the aggregate export is reviewed.

## Route definitions

The audit observes the actual selected pages during the existing linked score call. No answer or evidence label enters the observer. Live diagnostics are recorded once before any forced or head-off interventions. Candidate sets include legitimate fallback pages and exclude the automatic recent page.

| Router | Maximum returned candidate slots | Region interpretation |
|---|---:|---|
| Exhaustive | 40 | Up to four complete regions and admissible pages in the open region |
| Indexed | 64 | First four distinct regions induced by the shortlist |
| Lexical | 62 | First four distinct regions induced by the shortlist |

Digests and counts are checked on the original 32 development documents and all 512 linked queries. Results include pooled, per-language and per-task counts for every query and the first query in each document. Candidate, shortlist and selected stages report page totals, complete evidence sets and exact answer rates conditional on each complete set. First-required measures whether the first selected page contains any required evidence. First-evidence measures the first required page in task order. Reply-first uses the page containing the answer for span, two-hop and latest-value tasks. Arithmetic has two operands and no single reply page. Stale-first counts obsolete pages ranked first for updates. Empty denominators remain unavailable.

Region coverage is not directly comparable between coarse search and shortlist-induced groups. A shared evaluation protocol also leaves differences in training and architecture as possible explanations for observed gaps.

## Additional position check

The position flag includes the original primary retrieval and language panels. It reports a separate post hoc analysis on the same 20 English and 20 Chinese documents at 16,384 positions. Each document keeps the original query, answer and evidence-removed background. Insert the same 12 tokens at offset zero and at one plus the document index modulo four inside the same 16-token page. Each nonzero offset occurs five times per language. A fixed companion lies halfway around the admissible archive and is independent of the model and key.

Compare the live read, forced correct page first and the identical forced pair in reverse order. Each forced intervention rebuilds the linear exclusion. Every copy-enabled model also supplies vocabulary-only predictions on the same prepared bank and reveal RNG, without another lookup. The original live routing, first loss, first token success and exact generation must replay the primary probe. A discrepancy invalidates the output. The report keeps exact and first-token counts, mean causal and masked losses and 10,000 paired document draws stratified by language. Paired binary differences are rates. A zero-width empirical interval at zero successes does not establish a zero population rate.

## Independent scoring readback

The offline reader authenticates root and child receipts, then recomputes development metrics, selection coverage, linked scores, copy and position contrasts and paired intervals from private records. The data flag additionally regenerates only the original development input digests. It does not rerun model inference. To check one output, supply one run and omit the matched flag. To compare the three routes supply the complete set.

    python -m evaluation.route_replay \
      --run "$OUT08" "$SHA08" --run "$OUT14" "$SHA14" --run "$OUT17" "$SHA17" \
      --data "$DATA" --matched "$REVIEW"

The matched output requires one distinct checkpoint per router, the same exposure and original binding identities. Resample documents in eight task and language strata for stage coverage, first-page success, exact generation and token-weighted causal NLL. The direction is given in each contrast key. The intervals are exploratory and conditional on these weights. Keep the combined review private until disclosure review. No gate or submission is triggered.
