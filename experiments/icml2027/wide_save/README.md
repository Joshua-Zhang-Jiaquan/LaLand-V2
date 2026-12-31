# Ordinary saves during the 131K and 262K stages

Use the standard library from the experiment directory. Supply the local root
that contains the results directory and use a checkout with the reviewed public
profile receipt for the reader.

~~~python
from pathlib import Path
from wide_save import inspect, text

receipt = inspect(Path("snapshot"), "F2", 11008)
~~~

| Training width | Anchor profile | Ordinary save steps |
| --- | --- | --- |
| 131,072 | 11,002 | 11,008, 11,136, 11,264, 11,392 |
| 262,144 | 11,514 | 11,520, 11,648 |

The supported readers are F1, F2, H1 and H2. The first ordinary save in each
row follows six additional updates. Positions follow the complete training
schedule, including the alignment update and 16 examples per wide update.

The checker verifies the individual public boundary receipt, its five sidecar
hashes and the 120 profile records. It recomputes the measured profile,
checks the subsequent update sequence through the requested step and binds
its clock, recipe, replay, packet inventory, positions and ordinary loss.
Later log lines and the mutable latest pointer do not affect this check.

The receipt contains `arm`, `step`, `size` in bytes, the raw SHA-256 digests
`sha256` for the model file, `sidecar` for metadata and `dev` for the report,
plus `positions` and `nll` in nats per token. The checker hashes the file
without deserializing tensors. If the worker already rotated the payload,
pass the entire previously authenticated receipt as `prior`. The checker
compares every field and warns on stderr. The old size and digest then rely
on that earlier observation. A missing first observation, a changed file or
a symlink fails the check. This assumes a trusted checkout and prior receipt.
It makes no independent scheduler, allocation or model correctness claim.

`text(report, anchor)` accepts the two decoded development reports and returns
`None` on success. Both ordinary panels must match the original step 8,954
document and target commitments. It recomputes the per-domain and pooled
4K and 16K scores, normalizations and paired loss gaps. The anchor also has
40 constructed examples with the original suffixes and 40 retrieval trials.
Only their structure and suffix identity are checked here. The ordinary scores
cover 256 reused development documents capped at 16,384 tokens. They measure
language modeling at that cap and give no direct evidence of longer retrieval
or promotion eligibility.

Run the generated fixtures with the following command.

~~~sh
python -BS -W error -m unittest discover -s wide_save/tests -v
~~~
