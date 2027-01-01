# Paired D2 decoder check

[Fixed design](DESIGN.md) · [Execution](measure.py) · [Arithmetic verifier](validate.py)

From `experiments/icml2027` in the existing training environment run

```sh
python -BS -m unittest discover -s decoder_unit/tests -p test_validate.py -v
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s decoder_unit/tests -v
```

A caller with one exclusive device per process can use

```python
from decoder_unit import run
from decoder_unit.validate import verify

report = run(device)
verify(report, expected_mode="cuda_graph")
```

Use the current indexed H100 on its default stream with strict D2 settings active from process startup, including `CUBLAS_WORKSPACE_CONFIG=:4096:8`. The CPU mirror takes `torch.device("cpu")` and reports mode `cpu_mirror`. Either call needs one Torch thread, ordinary gradient mode and FP32 CPU defaults. The caller owns device selection, memory limits, rank coordination, report custody and allocation costs. Finish all other device work beforehand. This module has no collectives. Its profiling resets allocator peak counters, synchronizes the device and may flush idle cached blocks during graph construction. Keep it separate from any training memory or timing interval.

The report contains numeric aggregates only plus protocol tags and boolean checks. `verify` needs only the standard library and rejects unexpected fields or inconsistent summaries. It cannot authenticate the producer. Each pair lists elapsed milliseconds per complete decoder unit based on the host wall clock and CUDA events. Positive paired differences favor the graph. The nominal 64-unit products assume those differences add linearly. Timer noise, other kernels and inter-rank overlap can invalidate this assumption.

The 200M fixture returns 571,560,452 logical bytes per unit, including all 197 FP32 parameter derivatives. Graph measurements include cloning the results away from both capture pools. The input byte count excludes unused padding in the strided gradient. Allocator readings are rank-local process totals, including any prior resident tensors. Graph pools stay allocated during both timed arms. External libraries and board usage need separate monitoring.

The explicit checkpoint control covers the decoder boundary only. A training implementation would have to preserve how memory-bank derivatives accumulate with copy-head and latent-state gradients, as well as optimizer and distributed ordering. No training path imports this code.
