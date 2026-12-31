# Direct vocabulary gradients for fixed-condition students

This generated CPU prototype tests one extra change to [state_speed](../state_speed). The student still uses a row-scoped BF16 table cast, retained activations inside checkpointed segments and direct group execution. The [adapter](__init__.py) installs the [projection_grad head](../projection_grad/candidate.py) on a fresh tiny student. It sends only the original model channels into vocabulary CE and leaves the extra 32 alignment channels for the copy head. Each CE derivative writes directly into a fresh full FP32 table gradient and clears the padding. Autograd still accumulates the tied embedding contributions.

Use `net = state_direct.make("D2")` and wrap one complete streamed forward and backward in `with state_direct.row_scope(net)`. Supply the frozen teacher features, seeds and uncached BF16 autocast exactly as for the control. The scope requires one padded derivative per original projection. Restore weights into a fresh candidate to keep the instance-local adapter. There is no worker integration.

## Generated comparison

From `experiments/icml2027` run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s state_direct/tests -v
python -B -m state_direct.probe
```

The [single-process check](tests/test_direct.py) executes each rank's two rows serially, averages the two local gradients, clips at norm one and updates AdamW once. Three plain rows and one linked row with 11 labels retain the original global denominators. At width 288 all four students P1, P2, D1 and D2 exercised clipping and matched the control byte for byte on outputs, intermediate gradients, averaged and clipped gradients, updated weights and optimizer state. A separate D2 update at width 256 and tile size 13 matched across 64 CE derivatives.

The [probe](probe.py) measured D2 on one linked and one plain row of 288 positions apiece. Both paths issued ten original and ten replay vocabulary projections, with two BF16 row casts of 3,072 bytes each. The linked row had 0, 4, 4, 0 and 3 targets. Even its two empty segments each produced a full table derivative.

| Two rows together | Active FP32 temporaries | Full FP32 gradients | FP32 result bytes |
|---|---:|---:|---:|
| state_speed | 10 | 10 | 125,440 |
| state_direct | 0 | 10 | 64,000 |

The counter sums eager ATen result sizes for the active cast and slice backward or the direct full allocation. It checks that each direct gradient receives a BF16-to-FP32 copy in place and zeros only its tail. Removing ten 96 × 16 FP32 temporaries saved 61,440 bytes of allocation work in this scope. Projection GEMMs, optimizer state and other allocations are excluded. Peak live memory and update speed remain unmeasured. The inherited [long-row memory risks](../state_speed/README.md) remain.

A separate [optional two-rank adapter](distributed.py) checks generated updates and restarts against the pinned native CPU record. It requires the same CPU math path and PyTorch build.

```sh
for arm in P1 P2 D1 D2
do
    python -B -m state_direct.distributed "$arm" || exit 1
done
```

## Distributed replay

Two independent two-rank runs of each generated student reproduced the [native updates and restart fingerprints](distributed.json) on December 31. All eight structured reports agreed. In one D2 run the two Gloo connection notices arrived in reverse order. The [collector](collect.py) validates the exact notices for ranks zero and one before comparing canonical JSON byte for byte. This command expects the recorded Gloo build. The existing DDP warning about searching for unused parameters appeared here too. The test keeps that setting fixed.

~~~sh
export GLOO_SOCKET_IFNAME=lo
root=$(mktemp -d)
for pass in first second
do
    mkdir "$root/$pass"
    for arm in P1 P2 D1 D2
    do
        python -B -m state_direct.distributed "$arm" >"$root/$pass/$arm.json" || exit 1
    done
done
python -BS state_direct/collect.py --passes "$root/first" "$root/second" | cmp - state_direct/distributed.json
python -BS state_direct/collect.py | cmp - state_direct/distributed.json
~~~
