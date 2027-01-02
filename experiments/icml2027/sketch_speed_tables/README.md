# Report the optional bounded reader timings

Use the complete public result of [the timing reducer](../sketch_speed/report.py).
The [comparison protocol](../sketch_speed/DESIGN.md) fixes two policies, four
implementations, three clocks, 16 documents and 128 requests. The renderer
uses only the Python standard library.

```python
from sketch_speed_tables import render

markdown = render(summary)
```

Pass the original dictionary or the result of decoding its JSON. The output is
a deterministic Markdown string with one trailing newline. It contains only
aggregate counters, ratios, storage figures and digests. Phase tables use
milliseconds summed over 16 requests. Paired ratios use summed baseline time
divided by summed candidate time. A win counts a faster candidate.

The renderer checks the public fields, schedule, expected calls, phase
sums, means, pooled ratios, saved time, interaction, direction flags,
unresolved ticks, memory layout and numerical error bounds. Inconsistent
inputs raise `ValueError`. Document-level counts and domain ratios can only be
checked for consistency at this stage. Authenticating individual outcomes,
source files and input bindings requires the original reducer and receipts.
The report covers additional reader work given precomputed neural outputs.

From `experiments/icml2027`, render a previously verified aggregate without
importing the measurement packages or compiling any code.

```sh
python -S -B -c 'import json, sys
from sketch_speed_tables import render
sys.stdout.write(render(json.load(sys.stdin)))' < summary.json > report.md
```

Run the synthetic checks in the same directory.

```sh
nice -n 15 python -S -B -Werror -m unittest discover -s sketch_speed_tables/tests -v
```
