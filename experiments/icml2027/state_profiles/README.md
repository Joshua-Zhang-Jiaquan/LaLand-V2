# Student width profiles

Use this read-only check after authenticating the latest checkpoint, its sidecar
and the matching student run. Pass the sidecar's step and stage-indexed replay
mapping. The output maps decimal context widths to the canonical digest of the
corresponding `training.audit.profiles` job record. The most recent digest
agrees with `cycle_four.train.profile` after the first 120 updates.

~~~python
from state_profiles import verify

profiles = verify(out, step=receipt["step"], replays=receipt["replays"])
~~~

The opening update has no sample. Starting at the second update the sample
must match the checkpoint, replay JSON, execution bytes and the logged clean
update. Each completed 20-update warmup plus 100-update measurement adds one
profile. A pause earlier in a stage preserves previous profile digests. The
15,936-token tail at update 8,834 is outside every timing window. This check
ignores uncommitted files beyond the cursor and never opens restart receipts.

For all four 200M arms the sample covers 11,523 values per rank. The packed
16K update uses four rows per rank and one mass check. Later widths use two
rows per rank with a check per 4,096-token segment. The first two blocks of
each row have no residual background mass. Trace totals include teacher work.

The audit checks finite, nonnegative differences and excludes scalar differences
incompatible with the logged endpoint and trainer tolerance. The stored extrema
cannot reconstruct the original elementwise relative-error test. Estimated
matrix rates use the traced operation mix and measured steady throughput.
They do not measure hardware utilization or establish numerical equivalence.

Run the generated checks with `python -B -m unittest discover -s state_profiles/tests`
from `experiments/icml2027` using the normal one-thread CPU test environment.
