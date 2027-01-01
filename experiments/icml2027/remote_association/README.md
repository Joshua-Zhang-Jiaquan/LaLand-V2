# Counterfactual value associations

[Final F2 measurements](TABLES.md) · [Aggregate](result.json)

Removing the opening’s key–value associations changed loss too little to establish either primary effect on these 40 constructed histories. Native minus factorized loss was −0.0000594 nats on intact openings. The exchange penalty changed by −0.0001966 nats. Both simultaneous 95% intervals include zero. The result leaves the role of distant associations unresolved. It supplies no evidence for removing the map or for scaling the reader.

The complete archive and its replay produced identical aggregates. All eight direct prefill and eight future-label checks passed. The following check reproduces the table from the pinned public evidence and tests the arithmetic. Private scores are needed to regenerate the paired draws.

```sh
python -BS -m remote_association.table | cmp - remote_association/TABLES.md
```

The [design](DESIGN.md) fixes two primary contrasts and the interval rule before the final step. This is a secondary development analysis. The [endpoint](../remote_endpoint/README.md) must already have passed its independent checks. Its procedure, scores and eligibility rules stay unchanged.

The [observer](observation.py) changes the numerator of the opening's per-head linear memory, with exact addresses fixed and direct copying disabled. The [paired analysis](stats.py) estimates both directions of the exchange and keeps the 20 reciprocal pairs intact. The [entry point](./__main__.py) checks every original score and binding against the earlier aggregate before loading a checkpoint. It stores one private record for four factorized views of a pair. Generated tests cover small direct replays, mass conservation, future mutation, forced pages, the private record codec and the simultaneous interval calculation.

Run in the [historical CPU environment](../historical_reader/README.md) with one thread and hidden accelerators. Use the two independently verified boundary digests and the same model, chain and archive used for the registered [matched development calculation](../remote_endpoint/README.md). The earlier archive is read-only. Place the new folder outside both source directories, the repository and the original score archive. From `experiments/icml2027` run

~~~sh
python -B -m unittest discover -s remote_association/tests
python -B -c 'from historical_reader import launch; import sys; launch(["-m","remote_association",*sys.argv[1:]])' \
    --root "$ROUND" --pilot "$PILOT" --private "$NATIVE_ARCHIVE" \
    --rows "$ASSOCIATION_ARCHIVE" --pins "$PIN_11650" "$PIN_11778" \
    --checkpoint "$CHECKPOINT" --chain "$CHAIN" \
    --receipt "$NATIVE_RECEIPT" --expected "$NATIVE_SUMMARY" > "$OUT"
~~~

Here `NATIVE_SUMMARY` is the SHA256 of the verified `remote_endpoint/evidence/step-11778.json`. Append `--resume "$LAST_RECEIPT"` to continue a verified prefix and `--resume "$FINAL_RECEIPT" --replay` to recompute the complete report without a forward pass. Use the externally observed cumulative SHA256 after writing each pair. Compare a second output byte for byte before publishing an aggregate. Keep private records and scores out of version control.

This script retains both primary estimates when either fails. It cannot show improved generalization from a single constructed panel. Neither a new training decision nor a budget change follows from the result.
