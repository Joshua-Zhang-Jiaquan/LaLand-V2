# Capacity checks for the four original readers

The four readers F1, F2, H1 and H2 have 32 H100s between them. The additional 32 H100s cover the separate QR7 workload from January 1 at 01:16 UTC through January 3 at 01:16 UTC. There is no borrowing between groups. Creation, queueing, scheduling, startup, execution, stopping and restart all use capacity. See the [combined account](../qr7_account/TABLES.md) and the [overlap history](../commitment_review/README.md).

## What is verified

The [public function](__init__.py) receives an independently authenticated complete inventory. It checks one distinct receipt for each temporary job, only recognized reader identities and attempts, no duplicate live reader, valid statuses and counts, exact reconciliation with total commitments, both ceilings and the clock. It can check a proposed single original eight-card allocation. A QR7 commitment outside the window blocks that check. Terminals do not occupy a slot.

The operator must first verify the private request, receipt, manifest, project, runtime, GPU type and price for each job against the service, cross-check the live inventory including restarted jobs under the shared lease and retain the complete bill. Some aggregate views omit per-job GPU counts. The operator verifies eight cards per job before using such a view. The private scheduler keeps the original reader count in the reader manifest's `before` field. Its review records retain both group sizes and the combined count. They permit a separate audit of overall occupancy.

The temporary allowance ends at a fixed UTC instant. This read-only function has no job-control capabilities. The QR7 owner must arrange early release. A small remaining card count cannot lift a phase limit, change the price or grant a new training decision.

## Checks

From the experiment directory, run

~~~sh
python -BS -m unittest discover -s qr7_capacity/tests
python -BS -m qr7_account | cmp - qr7_account/TABLES.md
~~~

On January 1 at 01:41 UTC, all four original and all four QR7 requests reconciled to 64 active slots. Both the scoped count check and the original 32-card eligibility check rejected one additional eight-card reader in a read-only preview. No request was sent by the preview.
