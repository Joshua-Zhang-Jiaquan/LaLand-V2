# Verifying paired comparisons after archive compression

[Fixed contrasts and criteria](../archive_read/DESIGN.md) · [Reader](../archive_read/README.md) · [Retained bytes and work](../archive_work/BUDGET.md)

## Compression helped, with a measurable loss of information

[Paired results](TABLES.md) · [Aggregate evidence](result.json) · [Storage calculation](../archive_work/BUDGET.md)

On 64 familiar development histories, grouping the old keys by content
kept 63.48% of the loss improvement from storing every aligned key.
The primary compressed path, ClusterAll, was better than omitting old
keys on 61 of 64 histories. It still missed the prespecified retention
criterion.

Each row uses the same F2 weights and final 256 supplied tokens per
history. The neural decoder uses the most recent 4,096 positions. All
rows can look up earlier words in the full 16,384-position window. RA and the compressed rows
also use earlier keys from a separate pass.

| Stored information from the earlier 12,288 positions | Loss | Correct of 16,384 |
|---|---:|---:|
| RL · no earlier neural keys | 2.778280 | 8,106 |
| RA · all aligned keys | 2.637665 | 8,266 |
| Q · exact dot products and one-byte write surprise, local opportunity estimates | 2.639160 | 8,258 |
| TimeAll · four chronological means per page | 2.693268 | 8,158 |
| SwapAll · displaced assignments | 2.693460 | 8,167 |
| ClusterAll · four balanced content groups per page | 2.689018 | 8,168 |

**What was retained?** Compared with RL, ClusterAll saved 0.089263
nats per target, simultaneous 95% interval [0.070367, 0.108159].
Compared with RA, it cost 0.051352 [0.027815, 0.074889]. The entire
interval for this cost exceeds the registered 0.02 tolerance. The
ratio above divides the first saving by the 0.140615 saving for RA
against RL, using the unrounded means.

Of the 16,384 outcomes, 946 were repeats whose most recent earlier
occurrence was more than 4,096 positions away. They contributed
+0.098986 nats to the overall improvement over RL, including 64
greedy corrections and no regressions on that subset. The net gain
over all targets was 62 correct predictions. The other contributions
were +0.003374 from repeats across the crop boundary within 4,096
positions, −0.007743 from repeats within the crop and −0.005355 from
first mentions.
A retrospective split by word recurrence does not demonstrate
retrieval of the right fact, comprehension, or transfer to 524K.

**What can be reduced?** With the earlier dot products kept exact
and opportunity estimates local, rounding write surprise to one byte
changed loss by −0.000057 [−0.000145, 0.000031]. In contrast, grouping
the vectors raised loss by 0.049587 with the same byte precision and
opportunity rule. The choice of groups mattered. ClusterAll saved
0.004251 over TimeAll and 0.004442 over SwapAll. The extra global
opportunity estimates gave no resolved improvement over Cluster with
local estimates. Retain exact alignment as a reference when comparing
smaller representations of individual keys.

**What does it cost?** For the old key archive alone, 384 centers,
selectors and one byte per write used 506,880 bytes, down from
15,728,640 bytes for all the old BF16 keys. Adding the shared recent
keys and IDs changes the ratio from 31.03× to 3.62×. Neither count
includes the model, workspace, prefill or generation costs. The
current scorer still visits past positions. Its private replay timings
include analysis operations and cannot estimate serving latency.

### Verification

Two reductions produced identical bytes after replay of 64 histories
and seven edited histories. Every one of the 91 prefix checks passed.
After earlier memory interruptions, the replay continued from the last
verified document, retaining the original measurements. Independent
bootstrap reconstruction agreed to within 5 × 10⁻¹⁷ nats on the
estimates and interval endpoints.

Run the following from `experiments/icml2027` to check the public
aggregate and exact table. The private inputs are required to recreate
individual forecasts and repeat the resampling.

~~~sh
python -B - <<'PY'
import json,hashlib
from pathlib import Path
from archive_report import validate,render
d=Path("archive_report")
r=json.loads((d/"result.json").read_bytes())
assert r["measured"]==64 and r["replayed"]==71 and r["controls"]["checks"]==91
assert r["independent"]["maximum"]<1.e-12
for name,seal in r["protocols"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==seal
s=validate(r["comparison"])
assert len(s["effects"])==20
assert (d/"TABLES.md").read_text()==render(s)
print(s["checks"])
PY
~~~

## Reproduction from aligned forecasts

Use `archive_report.summarize(loss, hit, membership)` on the exact path set in `PATHS`. Each loss array is FP64 and each correctness array is Boolean. All arrays have shape 64 × 256. After scoring, derive uint8 occurrence categories with `history_profile.bucket` on the corresponding accepted 16K history. Use 0 for an occurrence inside the crop, 1 for a boundary crossing at most 4,096 positions back, 2 for an earlier occurrence more than 4,096 positions back, and 3 for a word absent from the observed history.

The complete family shares 20,000 domain-stratified document resamples across 20 contrasts. `validate(summary)` reconciles the published aggregate counts, gains and decisions. `render(summary)` emits Markdown with the 20 effects, four domains and occurrence slices. Each subset's contribution to the overall gain divides by the entire panel size. The corresponding within-group number uses only its own token count.

The five checks concern two loss tolerances and three improvement comparisons. Neither byte counts nor correction magnitudes establish latency. Repeated development evidence alone cannot confirm a model or support a claim about a longer context window.
