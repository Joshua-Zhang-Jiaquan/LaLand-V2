# Can the four readers finish the remaining intervals?

The [current table](TABLES.md) separates the price of all planned updates from the exposure while several requests are outstanding. A phase may finish with room even though a particular request cannot fit. This diagnostic has no launch, admission or promotion authority.

## Reproduce or refresh

Run from `experiments/icml2027` using the standard library.

```sh
python -BS -m unittest discover -s stage_outlook/tests -v
python -BS -m stage_outlook | cmp - stage_outlook/TABLES.md
python -BS -m stage_outlook --events
```

After reviewed updates to the public inputs, run `python -BS -m stage_outlook` to see the new table. The comparison with the archived table should then differ. The [stage account](../stage_account/README.md) determines each reader's last closed stop and any single open successor. Keep the existing attempt identities. Unmatched retries, failed allocations, holds, drift alarms or missing measurements need a separate review. The table digest covers the reader account, checkpoint links, rates, charges, holds and the combined QR7 account. A change to the external evidence also changes the cutoff digest. Authentication of the underlying invoices and reviews remains with the custodian.

## Rates and scope

The initial pin binds the first two closures per reader, the four 11,394 request identities and the reviewed [11,002 profiles](../width_trace/pins.json). At a closed opening such as 11,514 use the measured 100 updates after 20 warmups from [width_trace](../width_trace/README.md) or [width_activity](../width_activity/README.md), requiring agreement when both exist. This is the host's tail-duration basis. At a closed stage end such as 11,394 or 11,650 use the entire last [boundary interval](../boundary_snapshot/README.md) as the rate anchor for the next width. A partial refresh can have different anchor widths for different readers. Newer unpublished charges and open optimizer work get no credit. Hardware activity percentages do not predict positions per second.

All future times are conditional on successful checks and one clean allocation per interval. We reuse [width_forecast](../width_forecast/README.md) for the 16-sequence geometry, save and evaluation cadence, two discarded restart trials per allocation and one traced duplicate per opening. At a modeled rate R, seconds equal variable position equivalents divided by R plus fixed seconds. Modeled charges use all these seconds on eight cards. Only the scheduled training positions divided by R add to the optimizer clock.

* **Illustrative** holds each reader's rate constant. It adds 5% variable overhead, three minutes of setup, half a minute per save, one minute per text check and five per full check at 131K. Evaluation time scales with width.
* **Slower later** multiplies time per position by 1.25 per unmeasured doubling from that reader's latest closed anchor. It keeps the illustrative overhead. Once a new profile closes it supersedes the projected rate for that width.
* **Higher overhead** holds rates constant. It uses 15% variable overhead, five setup minutes, one minute per save and two and ten minutes respectively for 131K checks.

## Bookings, charges and time limits

The [combined account](../qr7_account/README.md) checks the latest reader cutoffs against the original QR7 booking snapshot. Each outstanding reader request initially holds its full duration. The conditional totals replace each reader hold with one modeled charge for the entire open interval. A separate temporary pool covers QR7. Every unresolved transfer reservation remains fully booked at every event, even after the last reader finishes. QR7 closures already included at the cutoff contribute actual charges once. The 85-second profile remains in the original diagnostic charges.

The CLI uses the external evidence cutoff in the combined account. For a later cumulative terminal export, import `public` from `stage_outlook.public` and call `public(terminal, pin=reviewed_digest)` under the QR7 verification rules. Missing closes retain their holds. Bookings confer no permission to run past expiry. The optimizer clock, phase rates and original 32-card count cover just the readers.

The conditional campaign cost sums actual charges across all phases and the remaining modeled reader charges. Conditional campaign room deducts both that cost and the remaining QR7 holds from 7,500 hours. Peak campaign exposure is the largest combined balance of charges and reservations across the opening snapshot and every event. The model prices no future QR7 release or additional bookings.

For the phase rate floor we hold other widths fixed, subtract all remaining fixed seconds at that width, then divide the remaining position equivalents by the available worker-seconds. This ignores transient booking peaks. The 500-hour optimizer floor and 500-hour finalist budget measure different work. Finalist covers 131K and 262K. Reserve covers 524K. Interrupted work stays excluded from the floor.

The event calculation starts all published open intervals together at time zero, with no assumption about partial progress. It compares independent starts after a reader's own closure against a barrier that waits for all lagging readers at each stop. Both respect existing holds. Ties use F1, F2, H1, H2 order. Only one eight-card request per reader can be outstanding. Apart from the combined account, the comparison assumes no other commitments or queue, review or calendar delays. Mean cards integrates the modeled outstanding count over elapsed time. It says nothing about actual GPU busy time, queue position or available cards.

The [qualification windows](../phase_cost/README.md) are fixed at 300 minutes for 262K and 510 for 524K. For a tail with D predicted optimizer minutes, the one-reader minimum is the ceiling of 1.05 D + 20 and the preferred duration is the ceiling of 1.45 D + 45. The smaller of campaign and phase room, less 0.1 H100-hour, limits the booking to whole minutes on eight cards with a 2,880-minute cap. A delayed request is reconsidered after a closure releases room. The modeled timeline ends if no pending release can help or at the first expiration. An expiration leaves its hold unresolved and credits nothing. Minimum rate uses the modeled fixed and variable costs for the displayed window. Later decisions could change the window itself.

The optional JSON lists each event in order. The `existing` entries all show the same starting account. Each `book` adds a hold. A `wait` changes no balances. A reader `close` replaces the full reader hold with the estimated charge and credits saved training once. The phase fields `charged` and `booked` and their campaign counterparts are balances after the event. The event field `campaign_room` retains the separate transfer exposure. Only `charge` and `credit` are increments. When all readers have finished, no events remain and the opening account is the peak. A failed development gate stops the forecast for review. These projections cannot establish actual charges, eligibility or completion dates.
