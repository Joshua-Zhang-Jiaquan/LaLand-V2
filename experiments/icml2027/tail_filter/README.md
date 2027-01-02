# Training-source eligibility check

This is one step of the [registered suffix audit](../tail_scope/DESIGN.md).
It consumes the same 40 previously assigned training parents as that audit,
in the same 20 pairs. It never loads a model, scores a target, searches for
replacement records or changes a training release.

## Custodian interface

Run once inside the trusted, single-thread CPU custodian process. Provide
the reviewed repository root and `experiments/icml2027` on the module path,
the approved `tokenizers` and `pyahocorasick` dependencies and the existing
metadata audit dependencies. Disable tokenizer parallelism. Pin the source
release outside the process and use immutable mounts. Do not expose the
checker or callback as a service.

```python
from tail_filter import verify

result = verify(pilot, audit_pin, load)
```

* `pilot` is the canonical absolute training pilot directory as a `Path`.
* `audit_pin` must be the independently verified `restart_audit.digest` of
  the metadata report. The registered value is
  `ecbaea931365fb58f4c94f8e1be064b041e6e39303048c4c1deacc90b69b8b19`.
  The checker recomputes the report before requesting any parent bytes.
* The trusted callback `load(entry)` returns the whole bound parent as
  immutable little-endian uint32 `bytes`. A complete check calls it once per
  parent. The custodian must authenticate the extent and file identity at
  read time, check overlap and duplicate histories and targets separately,
  and bind any later use to the very same bytes. No raw records are saved.

The only return fields are `version` (`tail-filter-v1`), `passed` and
`commitment`. Require `passed is True` and a complete digest. With a digest,
a false decision means a filter rejection somewhere in the whole inventory.
A missing digest means the check failed to finish or authenticate, including
on any callback exception. Stop in either case. Do not retry subsets.
Keep exception traces, inputs and matcher internals private.

## What is checked

The checker reproduces the [pilot overlay](../../hl-nex-pilot/materialize.py)
source hash and pins the [H/L builder](../../hl-block200/build.py), the
training manifests, provenance, tokenizer and original training exclusions.
It checks canonical regular files under the pilot's parent. It verifies
the historical relative pointer as a literal and never follows it.

Each whole parent must match its SHA-256, training split, text ID range
and the normalized prefix of the first 2,048 decoded characters. All
five views per recipient are decoded independently with special tokens
preserved. The original [curation policy](../../../laland/curation.py)
checks the parent, the intact crop through the 256 targets, the recent
266,240 IDs with those targets, the neural 3,840 IDs with those targets,
and the partner's opening joined to the recipient's recent view. Checking
the entire join catches matches across the boundary in either direction.
The single digest covers the ordered views, audit, source, implementation,
training manifest and aggregate decision. A pass confers no training
authority or independent evaluation status.

## Synthetic checks

From `experiments/icml2027` run `python -BS -m unittest discover -s tail_filter/tests -v`.
These use generated manifests and records, the source normalization and
exclusion code, and test doubles for the tokenizer, matcher backend and
metadata audit. They do not exercise native decoding, the real exclusion
inventory or the custodian's file reader.
