# Public check of long-stage matrix work

Run from the experiment directory with ordinary Python on one CPU thread. The verifier reads only public summaries and writes Markdown to standard output. It never launches training or takes a path to a checkpoint.

~~~sh
python -BS -m unittest discover -s width_trace/tests -v
python -BS -m width_trace > width_trace/TABLES.md
~~~

## Publishing one receipt

Keep each reviewed [allocation attestation](../width_checks/README.md) unchanged in a file such as `width_trace/evidence/F1-11002.json`. Use the exact SHA-256 of its file bytes in the separately reviewed manifest. The answer count is the integer recorded for the second credited update at that width. All readers and the later stage-end attestation must use the same count. The following plain-text example illustrates the format with an invented count and digest.

~~~text
{
  "answers": {"10884": 211},
  "artifacts": {"F1-11002.json": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}
}
~~~

Save the manifest as [pins.json](pins.json). List only published files, with exactly one answer count per represented width. Before any arrivals both maps may be empty. Preserve any development hold in the output. A preview and the two reviews under the dispatch lock check the same proposed work. They add no GPU updates or independent experimental replicates.

| Width | Profile stop | End stop | Answer count step |
|---:|---:|---:|---:|
| 131,072 | 11,002 | 11,394 | 10,884 |
| 262,144 | 11,514 | 11,650 | 11,396 |
| 524,288 | 11,770 | 11,778 | 11,652 |

## Reading the result

The [boundary chain](../boundary_snapshot/README.md) binds the opening profile bytes and allocation timing. A later attestation carries the opening trace unchanged even if the earlier attestation has yet to appear. The verifier checks statement hashes, eight-rank coverage, sampled extrema, board peaks, mass coordinates, gate status, event counts and time arithmetic. It preserves valid alarms. A false sufficient bound leaves the relative tensor check unresolved.

The [matrix calculator](../width_work/README.md) rebuilds the published work forecast and recovers the possible outer replay mode from each measured total. The independent target count prevents accepting a different workload with a plausible answer count. A full outer replay or a bypass is reported explicitly. Unsupported totals require investigation. Both observed multipliers use the 65K trace on the same reader. The expected multiplier uses that same denominator and the current update’s actual targets. Stage averages can differ.

Optimizer hours use update seconds times eight divided by 3,600. Clean exit times include additional work such as restart probes, evaluation and checkpoint saves. They differ from the boundary sidecar’s pre-exit clock. Public summaries cannot reproduce the private ticket digest, rank tensors, raw operator trace or clock events. Authentication depends on the separately reviewed file pins. No result authorizes a continuation.
