# Incremental decoding on the 131K F2 checkpoint

[Predeclared comparison](DESIGN.md) · [Paired timings and numerical audit](TABLES.md) · [Full record](trained-11394.json) · [Block cache](../read_incremental/README.md)

**The cache saved CPU time and changed one greedy decision.** At step 11,394 the ratio of full-body to incremental process time for the whole 131K request was **1.112×** at the median of the four paired comparisons. The ratios ranged from 1.093 to 1.116. This corresponds to a median reduction of 10.07%, calculated separately within each pair. The absolute medians went from 22.05 to 19.97 seconds. The ratio through the first prediction was only 1.007. Most of the saving came from subsequent decisions. The paired elapsed-time ratio was 1.103 for the whole request. At the shorter neural horizon with one query, the corresponding CPU ratio was 1.130.

Both paths attended to the same lexical history. Every decoder layer evaluated 64 positions with the block cache instead of 2,048. The pointer still evaluated 2,048 rows. Both methods still projected 64 vocabulary rows, accepted the same forced IDs and committed two clean blocks. The comparison includes building both histories on one CPU thread. The registered BF16 setting disables automatic parameter caching. A [separate design](../prepared_time/DESIGN.md) tests the built-in cache against explicit preparation.

## Numerical limits

The two runs at full context agreed on all greedy decisions in the repeated sequence. Yet 26 of 64 logit vectors differed. In a second sequence without any exact suffix matches, 58 of 64 differed, and the greedy choice changed once. The largest posterior total variation on that sequence was 0.00830. The pointer support stayed identical in all four pairs of runs. These are matched forced decisions from the same sequence. A greedy difference can change the following history in free generation.

Keep the original decoder as the evaluation reference. This is evidence of a numerical difference on a trained model, despite [agreement in the small BF16 fixture](../read_incremental/README.md). These generated IDs measure implementation behavior. They cannot measure language quality, deployment memory or accelerator performance.

## Checks and reproduction

The first warmup rejected an incorrect expectation of four bytes per cache value. A separate probe found the keys and values were already BF16. We corrected the verifier, added a negative test and restarted from the beginning. The completed record contains four successful warmups, 16 timed requests and eight untimed requests in four paired comparisons. At the first slot of each audited block the storage check required 56 distinct contiguous tensors of shape `(1, 1, 2, 79, 64)` at two bytes per value. The extra **1,132,544 bytes** are local key and value payload only. The model weights, lexical index, persistent neural memory, activations and allocator overhead are additional.

From `experiments/icml2027`, with the project packages installed, the public checks reproduce the old signatures, work budgets, schedule and clock ratios and check the numerical summaries. The full audit of every prediction requires the original checkpoint.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider incremental_time/tests read_incremental/tests
python -B -m incremental_time.table --sha256 e93ef081e1e82e503e6e2a5da8e2eb3ed38cb87ab39b5ad20b1e4ebc7e28884a | cmp - incremental_time/TABLES.md
~~~

For a fresh measurement on the authorized mount, use the [original reader](../historical_reader/README.md) and a new private output. A failed run must be kept separate from a successful one. Clock measurements vary between runs.

~~~sh
python -B -c 'from historical_reader import launch; import sys; launch(["-m", "incremental_time.run", *sys.argv[1:]])' --root "$ROUND_FOUR" > "$PRIVATE_OUTPUT"
~~~
