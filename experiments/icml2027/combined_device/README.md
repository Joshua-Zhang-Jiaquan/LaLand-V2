# Combining teacher capture and decoder weight reuse

[Verified full-update timing](TABLES.md) · [Diagnostic charges](../combined_account/TABLES.md) · [Student budget sensitivity](../state_history/COMBINED.md)

[Design and stop rules](DESIGN.md) · [Isolated measurements](../reuse_summary/TABLES.md) · [Worker sessions](../reuse_session/) · [Distributed checks](../reuse_updates/)

Two independent two-process CPU launches reproduced the [reference fingerprint](cpu.json) exactly. Each compared the original decoder replay with a version that refreshes BF16 projections once per row. All five comparisons passed across fresh and restored updates. Each launch also checked two updates through the timing code against its own first two candidate states. These generated CPU runs used one thread on each rank, Gloo, no active GPU and seed 42. The log contained a DDP warning about checking for unused parameters on a pass that used them all. We retained the original policy because different row types can follow different paths.

The 256-position CPU mirror retains native FP32 teacher extraction. It cannot reach a second 4,096-position teacher cut. A separate [encoder rehearsal](../encoder_unit/) exercises staging on longer inputs. The integrated H100 check must use the captured path on actual generated target rows. The CPU result grants no training credit or timing clearance.

## Reproduce the local check

From `experiments/icml2027` in the pinned environment, using an unused private output directory and a host with loopback communication enabled, run

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export GLOO_SOCKET_IFNAME=lo
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
for d in reuse_session reuse_updates combined_device
do
  python -B -m unittest discover -s "$d/tests"
done
python -BS -m reuse_updates.smoke --timing | cmp - combined_device/cpu.json
```

The two eight-H100 probes use separate attempts under distinct names. The first must verify target bytes against an independent teacher computation, including after restart. Admission for the second additionally requires the original scheduler receipts, elapsed-time charges and exact equality against the previous graph path. The launcher has no scheduler client. The [original comparison](../graph_device/TABLES.md) remains the latest measured rate at registration.
