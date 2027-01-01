# Shared GPU commitments

## January 1, 2027 · temporary QR7 allowance

The four eight-card training allocations were active when another eight-card profile entered the shared ledger at 01:19:40 UTC. Its own record listed 32 cards already committed. At 01:21:19 the live inventory showed 32 running and eight more committed. At 01:21:37 all 40 were running. The user confirmed a separate allowance of 32 H100s for QR7 from January 1 at 01:16 UTC through January 3 at 01:16 UTC. The profile fits that allowance. This corrects our initial interpretation of the shared limit. All four training jobs continued. The other profile finished successfully at 01:22:47. The inventory at 01:22:54 showed 32 running and no other commitments.

| Quantity | Observed |
|---|---:|
| Time with 40 committed, including the queue | 187 seconds |
| Extra profile billed time | 85 seconds |
| Additional diagnosis charge | 0.1889 H100-hours |
| Extra credited training | 0 H100-hours |

The profile request specified `task_priority=4`, as did the four readers. The scheduler returned a separate `priority=20` field. These observations do not establish a change in requested priority. We paused new requests during reconciliation. The original four jobs continued uninterrupted.

At 01:28:25 UTC, 32 original H100s and 32 QR7 H100s were running. The QR7 training requests all remained queued after the last safe full-duration start. Their owner must release them by January 3 at 01:16 UTC. See the [combined budget and timeline](../qr7_account/TABLES.md) and [capacity tests](../qr7_capacity). A QR7 slot cannot be reassigned to an additional reader.

The six closed diagnostics together account for 3.3556 H100-hours. The December overages below stand. The January profile is billed once and is inside the temporary QR7 window.

## December 31, 2026

The four registered cycle-four requests held 32 cards including time in the queue. Five additional 8-card development diagnostics entered the same ledger from outside the four-reader controller. The combined commitments exceeded the 32-card ceiling from 14:50:59 to 14:54:14 UTC and again from 14:54:42 to 15:19:15 UTC. This is a resource-control failure. It did not change the readers' training recipes.

| Combined commitments | Total duration |
|---|---:|
| 40 H100s | 6 min 27 s |
| 48 H100s | 21 min 21 s |

These figures use creation through terminal time, including pending jobs. They describe reservations. Actual simultaneous compute cannot be inferred from total billed time. The five diagnostics used 1,425 billed seconds on eight cards each, or **3.1667 H100-hours** in the diagnosis budget. One failed. All five count toward spend. None counts toward credited optimizer time.

The initial F1 promotion preview rejected the additional allocations. Before resuming, the operator checked every closed receipt against the scheduler, bound each historical entry to its request, manifest, specification and closure, and re-ran the shared capacity and phase accounting. All five were terminal before F1 finished. The preview confirmed 24 live or pending cards. F1's subsequent 131K qualification returned the count to 32.

Use one writer per approved group and a common accounting lease. Every submission must include queued, starting and restarting work across projects, use the shared lease, recheck immediately before creating a job, then verify the receipt. A new unknown or reopened diagnostic requires reconciliation. Independent submitters that do not use this lease can still cause an overlap. This report provides no submission capability.

## Reproduction

The [sanitized ledger](replay.py) contains only UTC times, anonymous slots, outcome and charge. The common reader interval starts at the latest reader creation and ends at the earliest finish. The source check uses private scheduler and ledger records. Public arithmetic is reproducible from the experiment directory.

```sh
python -BS -m commitment_review.replay
python -BS -m unittest discover -s commitment_review/tests
```
