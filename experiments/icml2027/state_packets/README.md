# Training inputs for paired predictive-state measurements

The [disposable worker](../state_controller/README.md) needs a packet callback on every rank. The independent owner of a planned comparison also needs an ordered set of expected row signatures. Use this module for both tasks with a read-only, authenticated training root. It exposes the first 120 updates at one of three long widths. It provides no evaluator or launcher.

```python
from state_packets import Packets, inventory

releases = inventory(training_root)
packet = Packets(training_root, 262144, releases)
schedule, sampler = packet.prepare()
```

Prepare the schedule **before** freezing the measurement plan. Independently record its sampler digest. Both treatments and all eight ranks need the same schedule and releases. The [Trial](../state_trial/README.md) checks the schedule against the frozen plan, and the [controller](../state_controller/README.md) checks the actual packet and training cursor again. Pass the instance as `run(trial, packet=packet, restore=restore, save=save)`. Keep the plan, schedule and row-level evidence private.

| Width | Updates | Training packets | Positions in 120 updates |
|---:|---:|---:|---:|
| 131,072 | 10,883–11,002 | 2 | 251,658,240 |
| 262,144 | 11,395–11,514 | 4 | 503,316,480 |
| 524,288 | 11,651–11,770 | 8 | 1,006,632,960 |

The inventory covers the 111 training release files in native order. No development release, held-out file or token payload from the initial screen is needed. The complete ordered digest must match the [trainer](../training/config.py). Every packet name comes from the selected profile. Open each path component without following symbolic links. Check the release identity, origin and shape before reading rows and tokens. The native Bundle constructor runs with [local bindings](../confirmation_training/binding.py) to the exact bytes used for its checksums. The returned token view has immutable backing. Row lookups decode fresh records so an edit to a returned list cannot change a later lookup. Keep the packet object and directory tree under a trusted owner's control.

One full packet costs 512 MiB of host token storage per rank, plus metadata, temporary rows and framework allocations. Only one is retained at a time. Verification and row decoding contribute to total worker cost. The sampler counts every native rank pair in training order. It also checks the global denominator and prefix evidence layout at each step. The release commitment identifies annotations and token bytes. The [input digest](../state_observe/commitments.py) independently covers the actual model inputs used to measure row equivalence.

## Checks

From `experiments/icml2027` with the training dependencies installed, run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s state_packets/tests -v
```

The generated suite covers mutation, path redirection, release substitution, packet boundaries, native reader agreement and the full address order at each width. A separate CPU check authenticated the actual 111-file training inventory and the first 131K training packet. For step 10,883, all eight input pairs agreed with the native label total of 256 over four annotated and twelve plain rows. This checks input preparation only. No student weights, device, runtime or admission decision was involved.

## Training input replay on January 1

The offline comparison authenticated 111 training releases and read the 14 packets that cover the three profile windows. Two paths produced identical sampler digests. The first constructed the labels and offsets directly from the packet rows. The [second](native.py) used the trainer's native row placement, input preparation and AR corruption functions, then the same observer used during a worker call. Both used the same authenticated packet snapshots. The comparison covers 5,760 rows in the planned order. No teacher or student forward pass is involved.

| Training width | Plain rows | Annotated rows | Answer tokens | Total CE targets |
|---:|---:|---:|---:|---:|
| 131,072 | 1,440 | 480 | 30,110 | 188,773,790 |
| 262,144 | 1,440 | 480 | 30,145 | 377,517,505 |
| 524,288 | 1,440 | 480 | 30,104 | 755,004,824 |

All tokens in a plain row are supervised. Only answer positions contribute to the annotated CE. For example, the final profile window covers 1,006,632,960 training positions and 755,004,824 CE targets. These are input counts. They contribute zero optimizer credits. All three CPU comparisons exclude the held-out split.

Run each width separately against its independent private sampler digest. P1, P2, D1 and D2 share the same row preparation settings. The replay checks these settings and uses P1's input functions.

```sh
python -B -m state_packets.native --root "$TRAINING_ROOT" --width "$WIDTH" --expected "$SAMPLER"
```
