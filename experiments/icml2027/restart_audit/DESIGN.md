# Stopped 65K training attempts

At 09:28:21 UTC on 31 December 2026 the scheduler recorded the same terminal state for all four attempts numbered 004. All four saved steps were 9,728. Training and cost logs, checkpoint sidecars, the ordinary development reports, replay checks, board traces and a minimal projection of scheduler receipts were copied separately before recovery. This analysis runs on private copies. It never submits, changes or resumes jobs.

Separate these quantities throughout.

1. Count the retained optimizer work through step 9,728 once per reader. Verify each receipt against its matching paired development aggregate, chronological optimizer durations and cost events.
2. Report unsaved optimizer time for the discarded suffix, the separate elapsed trainer time from the checkpoint event to the last recorded update, and the entire scheduler runtime for the 004 allocations. These quantities overlap. The scheduler and worker clocks can differ. Do not attribute a cause from timing, or add overlapping clocks, or treat the logged suffix as distinct progress. All actual spend remains chargeable.
3. For the next matched receipt, if the same four readers reach 9,856, test that the training prefix is unchanged, schedule cursors advance contiguously and new records for the discarded steps are unambiguous. Compare objective and gradient diagnostics over the repeated work. Verify second-attempt update identities and recorded clock consistency. A repeated update is useful for reproducibility diagnostics only. Do not optimize on discarded suffix values, infer exact optimizer equivalence from scalar summaries, or count the repeated data twice.

The archived terminal-state check is retrospective. The restart comparison was specified before any resumed results. This analysis has no authority to restart training or clear a gate.
