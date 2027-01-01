# Disposable state-loop checkpoint storage

This package supplies the two local checkpoint callbacks for one [state_controller](../state_controller/README.md) slot. It has no launcher, permissions, scheduler integration or training publication path. Keep the parent copy, first-credit snapshot, receipts and digests private.

## External witnesses

An independent host must complete the original [training review](../state_review/README.md) and authenticate the [paired plan](../state_measure/README.md) before either mode. The adapter accepts the following witnessed inputs.

| Input | Meaning |
|---|---|
| `plan_pin` | Canonical SHA256 of the frozen worker plan. The plan binds the checkpoint, teacher, full initial state, sampler, recipe and review. |
| `review` | Exact completed output of `state_review.inspect` for the student arm at 10,882, 11,394 or 11,650. Set the plan's `identity["review"]` to `state_measure.digest(review)`. |
| `context` | Original host context whose canonical digest appears in that review. It identifies the parent source and release. The paired worker's own release is witnessed separately in the plan. |
| `parent_identity`, `identity_pin` | Second return value of the host's [state_score.checkpoint.load](../state_score/checkpoint.py) and its independently committed canonical SHA256. This binds the expected payload hash and the complete metadata digest. |

Resolve the original hash and all external pins from trusted records independently of the files being checked. The driver has no signing authority. It verifies consistency with the supplied evidence. The host still owns its authenticity, gate history, software, teacher, allocation and billing checks. The evaluation loader returns a frozen student. An independent training-compatible restore with the original optimizer is needed to witness `plan["initial"]` before changing learning rates. Include the deterministic nonpersistent target basis in that witness.

Stage a private, immutable copy of the original `step-NNNNNN.pt` and its exact native JSON sidecar in a dedicated directory with no other entries. Supply its absolute physical file path as `parent`. Use a distinct, previously empty 0700 directory as `scratch`, shared by all ranks in **one** slot. Each directory and file must belong to the worker user. The input directory may be 0500 or 0700 and input files 0400 or 0600. Symlinks, hard links, overlapping paths and training result directories with other entries are rejected. Keep these directories outside live storage. Each worker needs Linux private mappings, access to its own open descriptors through procfs, coherent shared directory visibility, rename and file and directory fsync. Use one trusted writer per slot and exclude concurrent changes by the same user.

## Controller handoff

Every rank constructs its own adapter after [Trial](../state_trial/README.md) opens. Use a synchronized preflight for creation failures. The callbacks make no collectives. This example assumes the separately reviewed worker has established all the objects and pins.

```python
from state_controller import run
from state_storage import callbacks

def qualify(trial, open_packet, parent, scratch, plan_pin, review,
            context, parent_identity, identity_pin):
    io = None

    def prepare():
        nonlocal io
        io = callbacks(
            trial, parent=parent, scratch=scratch, plan_pin=plan_pin,
            review=review, context=context,
            parent_identity=parent_identity, identity_pin=identity_pin,
        )
        return plan_pin, identity_pin

    with trial._action():
        trial._boundary("storage-ready", prepare)
    return run(trial, packet=open_packet, restore=io.restore, save=io.save)
```

Every rank reads the original twice and restores the first credit once. Only rank zero writes. The controller shares its observed hash after readback. The two restores of the original verify the original packet prefix using the trial's complete release map with the registered inventory digest. The first credit binds its packet, offset, cumulative positions, mode, plan and entire update event. The caller supplies `open_packet` and remains responsible for independently verifying the actual packet bytes.

The file format follows [training/store.py](../training/store.py). Each read checks the native receipt, hashes the payload and maps the verified inode with `weights_only=True`. It verifies model tensors, AdamW counters, ordered groups, scheduled learning rates, finite moments, nonnegative variance and full state fingerprints before applying the state. The loader preserves current gradients for `Trial.loaded` to clear. Rank zero verifies the clipped gradients and sample before writing. The controller repeats the resident check afterwards. Teacher tensors and gradient buckets are excluded from serialization.

Rank zero stages both files in `.writing`, syncs them and renames the directory to `credit`. It reopens `credit/first.pt` and `credit/first.json` and verifies the complete post-update state. No latest pointer is written. A failed callback invalidates the slot. Abort peers, discard resident state, quarantine incomplete output and charge the attempt. A partial device load has no rollback guarantee. The worker owns cleanup after all ranks release their mappings. Include all I/O, hashing, synchronization and scratch teardown in the worker clock. The checks add CPU traffic and a full pre-save state observation. There are no hardware memory, filesystem or speed claims.

## Generated checks

From `experiments/icml2027` with the project dependencies installed, run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s state_storage/tests -v
```

The tests exercise the private controller sequence using the existing generated CPU fixture, tiny tensors, real AdamW, synthetic packet commitments and simulated ranks. They check native loader compatibility, exact rank-zero and peer restore, readback corruption, partial writes, metadata changes, storage aliases, malformed state and a changed clipped gradient. The public adapter rejects a generated trial. Actual students, training data, distributed hardware and the shared storage system remain untested here.
