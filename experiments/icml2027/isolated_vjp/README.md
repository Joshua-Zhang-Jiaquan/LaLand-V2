# Isolated operator repeatability

Use this [fixed diagnostic](DESIGN.md) before any model construction, in an
exclusive single-threaded process. It imports Torch lazily. Inputs, cotangents
and the RNG are local to the probe. No model, checkpoint, network, scheduler,
distributed operations or file I/O are required.

From `experiments/icml2027`, run the geometry and host comparison tests, then
the optional tiny CPU mirror in an environment with PyTorch.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -BS -m unittest isolated_vjp.tests.test_contract -v
python -B -m unittest isolated_vjp.tests.test_metrics -v
CUDA_VISIBLE_DEVICES='' python -B -m unittest isolated_vjp.tests.test_cpu -v
```

`from isolated_vjp import run_cpu` exposes `run_cpu()` for the CPU report.
It uses 256 positions, a 32-token window, tile and head widths of eight,
32 pages and eight blocks. CPU results only check orchestration.

In a separately approved device diagnostic, the caller first selects and
initializes its indexed BF16 CUDA device. Pass that `torch.device` on its
default stream outside inference and autocast. Use one CPU thread. The probe
uses scoped deterministic settings and math-only SDPA contexts. Other modes
inherit the caller's attention backend selection. These settings are process
global, so do not run concurrently with other Torch work in the same process.
If the study requires a cuBLAS workspace setting, pin it before CUDA starts.
The probe leaves the process environment unchanged.

```python
from isolated_vjp import run

report = run(device)
```

The JSON-ready report has four cases under `cases`, twelve operator and mode
combinations, and at most 36 vector–Jacobian products. `complete` means that
every combination ran. Inspect each successful cell's `forward`, `backward`
and, on alternatives, `vs_default` summaries for `hash_equal`, `max_abs` and
`max_fraction`. Forward and backward comparisons within a mode cover all three
repeats. Cross-mode comparisons use only the first repeat of each mode.
`backends` contains graph hints and can include `unknown`.
Strict deterministic operations that are unavailable report `status=unsupported`
and a short reason. These cells have no numerical result. Other failures
propagate. The report includes no raw tensors, addresses, hardware identifiers
or exception messages.

This isolates numerical variation on two generated operator shapes. It does
not test compiler fusion, an entire student update, throughput or restart
qualification. A stable probe can miss other sources of variation.
