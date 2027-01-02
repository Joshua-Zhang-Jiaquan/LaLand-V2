# Compact-key arithmetic

From `experiments/icml2027`, call the two pure standard-library functions.

```python
from archive_work import budget, render

ledger = budget()
baseline = ledger["requests"]["16384"]["methods"]["RA"]
markdown = render()
```

The ledger uses decimal string keys for context lengths. Every method has
separate address and opportunity products, logical logit counts and retained
payloads. Ratios use the exact archive at the same length. The [crossed-reader
accounting](../semantic_crop/README.md) gives the 16K RA and RL controls.

The longer calculations preserve one center per 32 older positions.
`fixed_384_alternative` shows the sensitivity to holding the total number of
centers fixed instead. Two selector bits choose within an implicit group of
four centers, with the group determined from the position. The ledger assumes
packed selectors and excludes any explicit group table. Global keeps one
historical center at every width. No length is run or benchmarked.

Input and logit FP32 byte counts describe the size of each individual
array if materialized. Local keys can be shared across products. All eight
32-row opportunity blocks contribute to the MAC count. Process memory,
scalar expansion work and the time needed to create the original historical
states and surprise values cannot be estimated from these products alone.

```sh
nice -n 15 python -S -B -Werror -m unittest discover -s archive_work/tests -v
nice -n 15 python -S -B -c 'from archive_work import render; print(render(), end="")'
```
