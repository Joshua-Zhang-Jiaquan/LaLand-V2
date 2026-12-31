# Comparing activity across training widths

[Paired training activity and energy estimates](TABLES.md) · [Case-free checks](report.py)

Rebuild the tables from verified records with `python -BS -m width_activity.report`. Each comparison requires a verified profile at both widths.

Run from the experiment directory on a fixed, independently authenticated offline copy. The comparison reads the selected reader's profile and checkpoint metadata, training and cost logs, and eight-card monitor CSVs. It writes a case-free JSON report to standard output. It needs no model payloads or training data.

~~~sh
python -BS -m unittest discover -s width_activity/tests -v
python -BS -m width_activity --root "$SNAPSHOT" --arm F2 --width 131072
~~~

Choose F1, F2, H1 or H2. Each call compares one wider profile with the same reader at 65,536. The public [boundary chain](../boundary_snapshot/) supplies the receipts. Before the wider profile is published, append the following arguments with a boundary receipt and an independent digest of its raw bytes.

~~~sh
--boundary "$RECEIPT" --sha256 "$RECEIPT_SHA256"
~~~

The optional receipt must pass the public validator and agree with any published counterpart. The validator checks its predecessor link when the previous receipt is public. A separate audit must still authenticate the logs and payload. The boundary's periodic means cannot uniquely identify the underlying CSV. The report commits to the selected sensor groups for reproducibility.

| Width | Credited updates | Compared updates | Evaluation excluded |
|---:|---:|---:|---:|
| 65,536 | 8,835–8,954 | 8,855–8,953 | 8,954 |
| 131,072 | 10,883–11,002 | 10,903–11,001 | 11,002 |
| 262,144 | 11,395–11,514 | 11,415–11,513 | 11,514 |
| 524,288 | 11,651–11,770 | 11,671–11,769 | 11,770 |

## Interpretation

* Reconcile all 120 updates, the boundary monitor aggregate and the [100-update hardware profile](../width_checks/) after 20 warmups. The throughput ratio uses these 100 training durations. Reproduce the earlier [65K activity comparison](../activity_phase/) before reporting a difference. A changed schedule, restart inside the profile, ambiguous clock or missing endpoint measurement fails validation.
* For sensor pairing, exclude the evaluation-bearing update because its cost event follows development. Use all eight timestamps in one update with at most 100 ms spread. Average snapshots within each observed update, then average updates equally. Missing updates stay missing. The endpoint comparison uses the same observed updates. Its descriptive 95% interval uses 4,000 circular block resamples of ten updates at seed 42. Width differences are descriptive comparisons across stages of one run.
* The monitor section describes first-card assignment and possible exclusions. The accepted section pools strict snapshots. Per-card means follow monitor indices 0 through 7 within each allocation. Card identity can change between jobs. Mean card range is the average within-snapshot maximum minus minimum GPU busy in percentage points. Time skew is in milliseconds. The regular-only sensitivity summary omits updates with a gap over three seconds between consecutive snapshot midpoints or to an update edge. Polling nominally occurs every two seconds. A null sensitivity result means no qualifying updates.
* Estimate millijoules per training position by multiplying mean sampled watts per card by eight cards, the synchronized update duration and 1,000, then dividing by 16 times the width. Average over observed updates. This approximation assumes polls represent each whole update. Sparse or delayed samples, smoothing and aliasing can bias it. It omits host and facility energy, evaluation and waits outside the measured updates. GPU busy cannot establish useful matrix throughput or the cause of uneven card activity.

## A slow monitor poll can span more than two seconds

On the first 131K profile two complete F1 polls took 4.042 and 4.339 seconds from the first card to the last. The initial parser rejected the file because both exceeded the nominal two-second polling interval. Each group had a distinct timestamp per card relative to the previous group and was bracketed by complete non-overlapping polls. The parser now distinguishes delayed observations from ambiguous ordering. A delay exceeding two seconds needs a preceding, non-overlapping poll and the next poll must start after it finishes. Duplicate, reversed, incomplete and unbracketed observations still fail. The independent 65K reproduction is unchanged.

The acceptance cutoff stays at **100 milliseconds**. Both delayed polls are excluded from all synchronized activity, memory and energy estimates. F1 had 1,733 polls in the 99-update window. The analysis excluded 19 and retained 1,714. Periodic activity averaged 46.92% across all 99 updates and 46.82% on the 84 with no gap above three seconds. The raw per-card estimate was 46.93%. Monitoring irregularity alone does not explain the difference from the 90.32% update-end reading.
