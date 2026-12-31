# Verifying pinned payloads at the long stages

A saved training position and a usable model are separate claims. For
every profile and stage end starting at 8,954, record the actual payload
length and SHA-256 alongside the byte digests for the sidecar, development
report, profile, replay and any required 131,072 probe. Verify the saved
cursor, stage, development panel type and fixed seed. At a promotion point
require the promotion flag to agree with the sidecar's hold status. Reject
a missing binary or changing inode, modification time or size. Record an
explicit reference to the predecessor and endpoint update. Verify every
intervening logged position and update clock. Summarize measured throughput,
sampled GPU utilization and board memory by weighting per-update samples
by elapsed update seconds. Keep sample maxima separate. Verify that
multiplying elapsed seconds by eight GPUs agrees with the reported clock.
Record the separate trainer clock, which includes other operations. Exclude
queue and scheduler time from both measurements.

Require independent stage-gate replay and an exact binary match before
requesting any continuation. No binary is deserialized here. The code
reads existing results and never schedules work. A passing report cannot
establish numerical safety, correctness of the original scoring method,
statistical power, project budget, successful scheduler closure or training
eligibility. The 65K stage spans an interrupted attempt. Its update clock
describes the accepted log and cannot be used as an invoice. Recovery
eligibility refers to updates after the restart at 9,728.

Report ordered digests and aggregates only. Do not export rank-specific
records, tokens, private file locations or validation cases.

The update log records one endpoint sample of GPU busy and per-rank
allocator peaks. Their elapsed-time-weighted values retain that sampling
bias. Also align the separate periodic monitor to training updates that
have no development pass. Report its mean over complete eight-card
snapshots as the utilization estimate, with periodic power, board use
and peak board use. Preserve the sampler distinction documented in
[the activity analysis](../activity_phase/README.md).
