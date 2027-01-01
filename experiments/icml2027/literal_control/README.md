# How far away is the answer?

The [distance audit](TABLES.md) splits two questions in the matched 524K development panel. Can the reader retrieve a distant value? After a nearby revision, can it stop returning that value?

All four readers retrieve the original in 40 of 40 cases at the end of training. The original ends **275,660 to 511,180** positions before the query. No reader repeats the value after removal. In the revision condition, the replacement ends just **108** positions before the query. Looking up the last matching eight-token key and returning the next four tokens gets every revision right with a 4K view. It abstains on every original in that view. With the whole history it also answers all original cases.

F1, F2, H1 and H2 answer 27, 28, 32 and 37 revisions correctly. This measures competition with the old fact. It cannot show that a reader integrates two distant updates. The rule knows the task format and supplies no language or general reasoning benchmark.

## Reproduction

From the experiment directory, regenerate the table from [aggregates only](audit.json).

```sh
python -BS -m literal_control.table --sha256 94c3c042390ad60187b9352852767b7f720cf569e1529062553cd3f9b8cfcc93 | cmp - literal_control/TABLES.md
python -B -m unittest discover -s literal_control/tests
```

The [protocol](DESIGN.md) specifies a post hoc control for the existing development reports. The [capture](capture.py) checked every constructed group and paired report twice using the registered historical code. It did not require model inference. Keep individual examples private.
