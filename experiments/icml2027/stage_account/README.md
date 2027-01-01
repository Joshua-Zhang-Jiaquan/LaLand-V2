# How much training counts toward the round?

[Current snapshot](TABLES.md) · [Pre-recovery costs](../restart_audit/reservation.json) · [Interrupted attempts](../restart_audit/stopped.json) · [Development stages](../cycle_four/README.md)

The initial clock for each reader includes successful allocations through 8,954. At the end of the 65K stage we add only updates 9,729 through 10,882 from the successful recovery. The difference between the 9,728 save and the 8,954 qualification belongs to an interrupted attempt. Those updates survive in the weights but receive no credit toward the round floor. The 401 additional discarded updates across all four readers enter neither save. At later stops we credit each completed allocation once. Width qualification is included. Development scoring, save time, replay, waiting and failed attempts never contribute optimizer credit.

The separate campaign clock starts from the pre-recovery phase ledger. It includes all billed work through that point and the six additional closed diagnostics. This account covers the original readers and excludes the four QR7 transfer holds. See the [combined budget](../qr7_account/TABLES.md) for actual campaign room after those reservations. Each subsequent reader request contributes its entire reservation until a verified closure replaces that reservation with the actual charge. This snapshot applies only to the listed attempts and historical cutoffs. A fresh scheduler inventory under the shared dispatch lease determines whether any new request fits.

## Reproduce

From the experiment directory, run the public summary and negative tests.

```sh
python -BS -m stage_account.table | cmp - stage_account/TABLES.md
python -BS -m unittest discover -s stage_account/tests
```

The private reconstruction uses `python -BS -m stage_account.table --ledger-parent "$PRIVATE"` with the four cutoffs at the end of the table. Each number is the last successful attempt after recovery. A plus sign adds one outstanding request, reserving it as open even if it has since closed. Four denotes the historical interruption before recovery. The reader order is F1, F2, H1, H2.

Private verification ties request, manifest, configuration, ticket, predecessor checkpoint, scheduler receipt and closure to the attempt. The public summary checks the release chain and arithmetic using the exported hashes and aggregate records. It cannot authenticate a private scheduler receipt by itself. No submission is possible through this package.
