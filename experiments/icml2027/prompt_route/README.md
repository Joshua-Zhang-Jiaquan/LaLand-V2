# One page chosen before the first prediction

[Fixed criteria](DESIGN.md) · [Inverted index](select.py) · [Streaming update](observe.py) · [Paired analysis](report.py)

The query is a set of IDs in a 3,840-token prompt. The selector ranks
23 openings by weighted cosine overlap using integer arithmetic. It
picks a single page once, with no tie breaker. The reader then decides
how much to trust that page using only tokens already observed. It
keeps the chosen page for all 256 predictions. A tied or empty search
uses just the recent reader.

The development experiment depends on the outcome of the
[full posterior study](../interrupted/README.md). Only a pinned,
passing aggregate can reach the private loader. The original study
must also reproduce exactly. The generated tests require neither
the trained model nor the original histories.

## Development status

**Closed.** The [parent comparison](../interrupted/TABLES.md) missed
its distance criterion on split 0. The verified result was rejected
before opening the development inputs for this experiment. Only the
generated checks ran. No real page-selection or serving result follows.

## Cost boundaries

A lookup visits one mask per distinct prompt ID and expands at most
22 weighted page contributions per mask. The flat control can visit
all 23. Both page normalizers plus the mask array occupy 992,510 bytes.
The selector can examine up to 3,840 masks in addition to building
the table from 282,624 earlier tokens.

A positive choice permits 256 earlier index probes for this suffix
instead of 5,888. Both the present implementation and the comparison
preserve the 23 openings for the matched checks. An implementation
that builds a selected index on demand would still have to keep or
retrieve its tokens. Runtime, peak working memory and total inference
cost require direct measurement.

## Reproduction

Use the [same single-threaded environment](../interrupted/README.md#reproduction)
from `experiments/icml2027`.

```sh
python -B -m pytest --import-mode=importlib -p no:cacheprovider -q prompt_route/tests
```

Only after an eligible parent result is independently verified, the
development command takes the earlier file and its trusted checksum.
It prints an aggregate. Do not use a checksum computed from an
unverified input as the authority.

```sh
python -B -c 'from historical_reader import launch
import sys
launch(["-m", "prompt_route.run", *sys.argv[1:]])' \
  --published "$PARENT" --expected "$PARENT_SHA256" \
  --root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT" \
  --private "$TERMS" --receipt "$RECEIPT" --shared "$SHARED" \
  --primary "$PRIMARY" --base "$BASE" > /path/to/first.json
```

Reproduce in a fresh process and compare the output bytes before
interpreting the comparisons. Use `prompt_route.verify.validate` with
the original parent object and `prompt_route.report.render` with the
validated comparison section. No case-level files are needed for
that aggregate check.
