# D2 costs after numerical failure

[Settled costs](TABLES.md) · [Anonymous entries](charges.json) · [Hardware evidence](../stable_device/TABLES.md)

The second arithmetic attempt and its timing run charged 8.5133
H100-hours in total. Neither earned optimizer credit. The original failed
attempt appears once in the opening balance.

```sh
python -BS -m stable_account stable_account/charges.json --sha256 c1fa865281281b87c343fb2a0ff1690a5a615c58d1121065da7de76efdc296da --arithmetic stable_device/arithmetic.json --arithmetic-sha256 0cc1b6f9628fb6c5c940a4cab0e9d68b28b1155e3df9112ef08f1d5331e8f668 | cmp - stable_account/TABLES.md
```

This offline table starts from the [first bill](../diagnostic_account/arithmetic.json)
and [failed numerical comparison](../diagnostic_summary/arithmetic.json).
It pins both files and replays the reader and QR7 account. The first job
finished successfully in the scheduler and passed two of five scientific
checks. Its 397 billed seconds on eight H100s already contribute 3,176,000
H100-milliseconds to each opening balance. Do not repeat that entry.

| Scope | Opening paid | QR7 held | Room |
|---|---:|---:|---:|
| Diagnosis | 45:40:48 | 0:00:00 | 454:19:12 |
| Campaign | 1191:46:48 | 1530:40:00 | 4777:33:12 |

Durations above are H100 hours, minutes and seconds. All 32 QR7 cards retain
their original transfer holds. The campaign includes diagnosis. New bills
earn zero training credit.

## Inputs

Use the exact [anonymous terminal format](../diagnostic_account/README.md#export)
with `stage_sha256` and `entries`. Include the cumulative **new** closures in order.

| Study in export | Request to verify privately | Wall limit | Maximum booked H100-hours |
|---|---|---:|---:|
| `numerical` | `stable-d2-131k-s42` | 30 minutes | 4 |
| `throughput` if separately run | `stable-rate-d2-131k-s42` | 120 minutes | 16 |

Use one eight-H100 allocation per row. Include failed, stopped, abnormal and
overlong attempts at their full billed amounts. Never add reports together.
An interrupted comparison can have a bill without an arithmetic projection.
A completed failed comparison can include its projection to show how many
checks passed.

For two rows provide a separately SHA-256-pinned `{summary, receipt}` JSON
projection from a complete new numerical replay. The first closure must
succeed within limits and precede the second request. All five comparisons
must pass the [existing arithmetic checks](../diagnostic_summary/README.md).
A new score can pass within tolerance without hash equality. A malformed,
overlapping or ineligible pair is rejected. Preserve the first bill and
reconcile any additional charges separately in that event.

Before pinning, independently authenticate the requests, hardware, terminal
records, timestamps, numerical receipt and two agreeing private replays.
Verify that the optional second request names that exact numerical bundle
and uses **the same Git commit and release bytes**. Anonymous scheduler
records and the public projection omit those fields. This table cannot
authenticate that binding, detect missing jobs or authorize further work.
Keep IDs, raw receipts, logs and unredacted reports private.

## Reproduction

Run from `experiments/icml2027` using independently recorded raw file digests.

```sh
python -BS -m unittest discover -s stable_account/tests -v
python -BS -m stable_account "$EXPORT" --sha256 "$PIN"
python -BS -m stable_account "$EXPORT" --sha256 "$PIN" \
  --arithmetic "$ARITHMETIC" --arithmetic-sha256 "$ARITHMETIC_PIN"
```

The callable is `stable_account.account(path, sha256=pin, arithmetic=None,
arithmetic_sha256=None)`. `prior_charge_ms` covers the failed predecessor.
`charge_ms` covers only the new rows. Each scope's `paid` includes both.
Costs use integer H100-milliseconds. Wall times use integer milliseconds.
The table flags QR7 window and budget violations and preserves negative room.
A scheduler success alone supplies no evidence of numerical agreement.
