# Frozen training-only coverage replay

Run this CLI only on the controlled training packets. The three release
digests and screen annotation digest match the constants in
`architecture/tests/linked_audit.py`. The CLI takes one directory and emits
only numeric counts under fixed field names. No checkpoints or tasks are
launched. Keep the directory argument and shell history private.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bridge_probe.training --training-root "$TRAINING_ROOT" > training-coverage.json
```

The program reads the screen, early training and later training releases
in that order. It verifies all three manifests before opening annotations.
Each packet must have 4,096 rows, 16,384 positions and 1,024 linked rows.
The metadata and token checksums must match the pinned manifests. Any
failure aborts without printing a partial report. There is no evaluation
input, path override for individual files or alternative manifest option.
The public artifact should contain only the successful stdout JSON.

## Eligibility

- The first aligned answer cut in each linked row follows the lexical
  diagnostic. Its separate `first_query` report contains 3,072 pooled
  queries. The additional `all_queries` report includes the first and
  subsequent eligible cuts, 49,152 total. Multiple cuts from one row are
  correlated. The two scopes overlap.
- Each of the 16 answer starts per linked row must be 32-token aligned.
  The first training packet uses the original annotation coordinates with
  the nine-position realignment. Later packets carry aligned annotations.
  All support pages must precede the automatically visible query page.
- Both selectors receive only tokens strictly before the cut. The lexical
  control reconstructs the boundary-weighted two-posting unigram and
  bigram policy. The frozen bridge uses two postings, 20-bit hash buckets
  and guarded reranking from commit `38bb877`. No annotation, task,
  evidence location, answer label or later token enters either route.

## Reading the counts

`training_only` separates the three packets. `pooled` sums counts by task
and scope. Divide each metric by `queries` within that same cell.

- `all_required_top2` requires the single answer page for span, the latest
  page for update, both operand pages for math and both anchor and reply
  pages for related. `all_evidence_top2` also requires the stale update.
- Each evidence role has separate `first`, `second` and `missing` counts
  under each policy. These three counts sum to the cell denominator.
- `both_hit`, `bridge_only`, `lexical_only` and `both_miss` partition the
  paired required-page outcomes. `changed_set` flags different selected
  pages. `reordered_only` flags the same pair in reverse order.

The CPU tests use generated fixtures and temporary test-process pins.
They do not open training or evaluation packets. This diagnostic measures
page coverage on training examples only. It supplies no development
generalization, answer accuracy or end-to-end language quality result.

## Observed training coverage

The [verified aggregate](evidence/training-coverage.json) pools 3,072 linked training rows. Each row has 16 questions. There are no independent test cases here. The fixed two-hop rule uses a 20-bit index. The direct comparator is the boundary-weighted lexical proposal. The table counts queries for which every required page appears in the top two.

| Query | Total | Direct | Two-hop |
|---|---:|---:|---:|
| Span | 19,744 | 19,067 | 8,023 |
| Update | 7,344 | 7,117 | 6,747 |
| Arithmetic | 9,808 | 8,753 | 8,619 |
| Related key | 12,256 | 15 | 11,190 |
| All | 49,152 | 34,952 | 34,579 |

The two-hop path solves a common failure in related queries. It also loses 11,044 span selections. Among updates, the old value came first on 3,439 questions compared with 1,523 under direct lookup. Across just the first question in each row, both-page coverage on related keys rose from 7/766 to 709/766 while single-page span coverage fell from 1,204/1,234 to 519/1,234. A query can therefore require quite different behavior even within the same allocation of two pages. The registered lexical screen stays unchanged.

We verified that the three packet totals reconstruct every pooled counter and that joint hits, joint misses and the two disjoint success groups sum to each denominator. Questions within a training row share context. Treat all analyses of these packets, including subsequent router changes, as exploratory.
