# Which page guides the first answer token in S37 and S38?

For an answer aligned to a 32-token boundary, **the discrete page choice for
the first token is independent of edits to the last eight prompt IDs**.
This holds for the unmodified sparse and hybrid controls with earlier IDs,
weights, positions and grouping fixed. It leaves the first token's
attention scores, hidden state and logits free to change.

## Index calculation

Use zero-based positions and half-open intervals. To score label j, the
[causal shift](../controls/network.py#L118) uses hidden state j minus one.
That state belongs to the block starting at
\(b=32\lfloor(j-1)/32\rfloor\). The [router](../controls/sparse.py#L43)
uses the normalized mean of embeddings in \([b-16,b)\) as its query.
The [index](../architecture/archive.py#L80) admits only pages strictly
older than this page. Parallel ingestion enforces the same bound when
later pages have already been projected. All layers share the choices.

Let z be the first answer position. The [development probe](../../hl-block200/evaluate.py#L55)
places its eight query IDs in \([z-8,z)\). At 16K, z equals 16,352.

| Scored label | Hidden position | Query page at 16K | Contains final key |
|---|---|---|---|
| First | z − 1 | [16,304, 16,320) | No |
| Second | z | [16,336, 16,352) | Yes |

[Prediction](../controls/network.py#L194) reuses the committed state for
the first label. [Development scoring](../evaluation/controls.py#L75)
records its route. Committing the first answer ID opens the next block
and its previous page includes the key. This timing also applies to a
longer aligned prefix. A key that enters the query can still fail to
change selection.

## Generated check

The check exercises the real embedding index, grouped attention,
cache and readout of each family. It uses 320 generated IDs, one small
layer, the production 256-dimensional page embeddings, ten query heads,
two KV heads and the original index seed. Both prompts contain the same
two historical keys on distinct pages. Seven IDs change in the final
eight positions. The last ID stays fixed.

1. Require identical first-read candidates, shortlist, regions and chosen
   pages. Hold the first answer ID fixed and require each second read to
   select the corresponding historical page first.
2. Move the edit one block earlier. Each first read must then select its
   matching page. This checks that the index can respond.
3. Give opposite signs to the keys in one value coordinate. Uniform local
   attention must change a first-token logit even with identical page
   choices. Muting the attention output must remove that difference.

The tests also split the cache before the edit and compare the development
adapter's first read to a full shifted forward pass. These checks concern
generated inputs and constructed weights. They give no numerical ceiling
on region hits, answer accuracy or distance. Earlier reads and the hybrid
background can carry useful information. The training and evaluation
implementations and selection rules remain unchanged.

Run on a CPU from the repository root. The geometry tests use only the
standard library. The remaining checks use the project environment.

~~~sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -S -m unittest query_timing.tests.test_check.Geometry
python -B -m query_timing.check
python -B -m unittest query_timing.tests.test_check
~~~

## Local check on December 30

All four CPU tests passed twice. The two [generated reports](../../../results/icml2027/qualification/query-timing.json) were byte-identical. On both synthetic controls, changing the key changed the first logits while leaving the first route fixed. Moving the edit one block earlier changed the first route. The [follow-up protocol](../query_replay/DESIGN.md) concerns the trained controls and remains separate from these constructed examples.
