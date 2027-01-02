# More precision for the leading coordinates of an earlier key

[Question and fixed decisions](DESIGN.md) · [Cost accounting](BUDGET.md) · [Codec](codec.py) · [Paired analysis](report.py) · [Earlier attempt](../dot_code/README.md)

**M** gives each earlier event a 160-byte key and one byte of write
surprise. It keeps 480 principal coordinates from a 640-dimensional
hidden vector. The leading 160 get four bits each. The next 320 get
two. The reader projects the current query once and looks up one
partial dot product per byte, without reconstructing the earlier keys.

At 12,288 earlier events this uses 1,978,368 bytes for event storage
and 1,260,160 bytes for shared parameters. Including recent BF16 states
and all token IDs brings the count to 8,546,944 bytes. This excludes
the neural model, lexical index, transient lookup tables, scores and
other working memory. Each query still visits every earlier event.

## Reproduction

From `experiments/icml2027`, using the [existing CPU environment](../dot_code/README.md),
run the generated checks and reproduce the storage table with

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider \
  rate_archive/tests dot_code/tests
python -B -m rate_archive.budget | cmp - rate_archive/BUDGET.md
```

The tests use synthetic inputs. They compare reconstructed products,
including tied cuts and partial query batches, and check accounting,
control signs, paired resampling and the 4K crop boundary.

A development replay additionally requires authorized access to the
same frozen F2 tapes, contextual reader and training prefixes as the
earlier study. No weights, data or per-history predictions are included.

1. Use `sample` on each of the 192 original training tapes in order.
   Join the samples by row. Run `codec.fit` twice, compare the leading
   directions to C1, verify the training codes and freeze the parameters.
2. Reuse the previous reader's local state, candidate counts and
   opportunity estimates. Run `close(books, name, earlier, surprise)`
   for each entry of `ARMS` before scoring. Supply the returned archive
   to `Reader` in place of the earlier C2 reader. Run the seven suffix
   edits and dense reconstruction audit before processing the rest of
   the matched panel. Require a second exact replay.
3. Join the five archived references to the seven new paths in
   `report.PATHS` order. Call `report.summarize(loss, hit, membership)`
   on path-indexed loss and hit arrays of shape (64, 256) and the same
   retrospective membership array as C2. Verify against the archived
   references and a second independent paired calculation. Call
   `report.render` to produce the tables.

The primary decision is fixed to M. Even a favorable result would
only justify measuring efficiency on this development path. The design
does not address generation at 524K or transfer to unseen histories.
