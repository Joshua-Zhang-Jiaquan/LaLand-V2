# Reading compressed earlier states

[Design and tests](DESIGN.md) · [Encoder](../archive_pack/README.md) · [Paired statistics](../archive_report/README.md) · [Storage and products](../archive_work/BUDGET.md) · [Earlier exact-key result](../crossed_history/README.md)

The existing contextual head uses previous neural states in three ways. Dot products score earlier events. Write surprise measures how predictable each accepted word was at its original position. A later computation checks which alternative words could have appeared at earlier positions. We keep those three inputs separate.

For 12,288 earlier positions, four groups per page need 384 BF16 vectors, 3,072 selector bytes and 12,288 surprise bytes. This is **495 KiB** in place of 15 MiB for the earlier keys. With the 4,096 recent keys and all word IDs included, the retained array payload is 5,815,296 bytes. ClusterAll uses 27.34% as many vector multiply-accumulates as the exact archive. It still processes scores over every earlier position. Encoding and word-level work have separate costs.

## Use with the training-side model

From the experiment directory use the same frozen `transfer_observation` interface `t` and full 16K parent as in the [crossed comparison](../crossed_history/README.md). The parent is built from the short neural trace scored on both the short and long visible vocabularies. The matrices are the frozen projection, shortlist output table, membership mask and full word embedding. The code below shows construction of the model inputs. Check the source, accepted IDs and time boundaries before calling it.

~~~python
from archive_read import Reader, write, decoded, reference
from archive_pack import pack

past = write(older, accepted, matrices, t.addr.surprise)
moved = write(older, accepted, matrices, t.addr.surprise, rotate=True)
dense = reference("D", older, past, moved)
packet = pack(older, past, "cluster")
small = decoded(packet, "ClusterAll")
reader = Reader(t, parent, recent, small, matrices)
~~~

Here `older` and `recent` are FP32 views of the BF16 state tapes. `accepted` contains exactly the first 12,288 observed word IDs, so no supervised target enters the archive. The rotation is used for the offline ablations only. For actual packing, finish a whole page before using its centers. Run the prior frozen evaluation with unchanged word IDs and vocabulary scores, passing this object's `build` and `evidence` as the two transfer hooks. The address hook sends its 258 recent queries to the compressed keys and gathers the scores by position. The global opportunity hook forms the 256 query products separately, then retrieves the latent vectors of the selected positions from the same centers.

Keep individual trained inputs private. Decompression verifies shape and selector balance. A separate receipt must authenticate the contents and order. Check every path against the [protocol](DESIGN.md) before calling `archive_report.summarize`. The budget table is an arithmetic projection. The generated tests exercise exact, rotated, rounded and compressed addresses and compare the opportunity gathers to a dense expansion. They do not measure trained quality.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for module in archive_pack archive_work archive_read archive_report; do
  python -B -m unittest discover -s "$module/tests" -v
done
python -BS -c 'from archive_work import render; print(render(), end="")' | cmp - archive_work/BUDGET.md
~~~
