# Shared commitment overages

## January 1, 2027

The four eight-card training allocations were active when another eight-card profile entered the shared ledger at 01:19:40 UTC. Its own record listed 32 cards already committed. At 01:21:19 the live inventory showed 32 running and eight more committed. At 01:21:37 all 40 were running. This exceeded the campaign limit. All four training jobs continued. The other profile finished successfully at 01:22:47. The inventory at 01:22:54 showed 32 running and no other commitments.

| Quantity | Observed |
|---|---:|
| Time with 40 committed, including the queue | 187 seconds |
| Extra profile billed time | 85 seconds |
| Additional diagnosis charge | 0.1889 H100-hours |
| Extra credited training | 0 H100-hours |

The scheduler reported priority 20 on the extra request. The four-reader controller uses priority 4. The additional profile came through a different launch path. A lock by itself cannot prevent a writer from recording 32 cards and then submitting eight more. On discovery the training controller held new requests, checked each identity and duration against the live service and included the extra charge in the [phase account](../stage_account/TABLES.md). The extra profile ended on its own.

The six closed diagnostics together account for 3.3556 H100-hours. Across both days the campaign had 40 cards committed for 9 min 34 s and 48 for 21 min 21 s. These are wall times with overlapping commitments. They do not imply 40 or 48 GPUs executing throughout. A participating writer must require the current commitments **plus** the requested GPUs to fit before submission. The four training workers take all 32 slots whenever all are open. A timing check or short profile counts toward this limit too.

## December 31, 2026

The four registered cycle-four requests held 32 cards including time in the queue. Five additional 8-card development diagnostics entered the same ledger from outside the four-reader controller. The combined commitments exceeded the 32-card ceiling from 14:50:59 to 14:54:14 UTC and again from 14:54:42 to 15:19:15 UTC. This is a resource-control failure. It did not change the readers' training recipes.

| Combined commitments | Total duration |
|---|---:|
| 40 H100s | 6 min 27 s |
| 48 H100s | 21 min 21 s |

These figures use creation through terminal time, including pending jobs. They describe reservations. Actual simultaneous compute cannot be inferred from total billed time. The five diagnostics used 1,425 billed seconds on eight cards each, or **3.1667 H100-hours** in the diagnosis budget. One failed. All five count toward spend. None counts toward credited optimizer time.

The initial F1 promotion preview rejected the additional allocations. Before resuming, the operator checked every closed receipt against the scheduler, bound each historical entry to its request, manifest, specification and closure, and re-ran the shared capacity and phase accounting. All five were terminal before F1 finished. The preview confirmed 24 live or pending cards. F1's subsequent 131K qualification returned the count to 32.

Keep one writer for all participating experiments. Every submission must include queued, starting and restarting work across projects, use the shared lease, recheck immediately before creating a job, then verify the receipt. A new unknown or reopened diagnostic requires reconciliation. Independent submitters that do not use this lease can still cause an overlap. This report provides no submission capability.

## Reproduction

The [sanitized ledger](replay.py) contains only UTC times, anonymous slots, outcome and charge. The common reader interval starts at the latest reader creation and ends at the earliest finish. The source check uses private scheduler and ledger records. Public arithmetic is reproducible from the experiment directory.

```sh
python -BS -m commitment_review.replay
python -BS -m unittest discover -s commitment_review/tests
```
