# Can the fixed causal decoder reduce dispatch overhead?

This opt-in microbenchmark isolates one [shared-layout decoder](../decoder_layout/model.py)
forward and its vector–Jacobian product (VJP). It uses fresh seed-42 D2 body weights
and generated tensors. The other three predictive students share this decoder
architecture. The full shape is **one 4,096-position segment, 28 layers and final
RMS**. The CPU mirror uses 64 positions and four layers. The experiment neither
reads training data nor installs a path in any model or worker.

## Run

From `experiments/icml2027` with the research dependencies available, run the
CPU checks with one thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s decoder_graph/tests -v
CUDA_VISIBLE_DEVICES='' python -B -m decoder_graph
```

The CPU path refreshes the same static inputs and overwrites persistent outputs
with eager calculations. It exercises storage ownership, arithmetic and restart
checks without a CUDA graph. A separate test compares the original two-mask
layer using `backward()` with the shared-layout VJP.

On a separately authorized, otherwise idle device in a fresh single-process
environment, the optional smoke check and the full H100 benchmark are

```sh
python -B -m decoder_graph --cuda-index 0 --size tiny
python -B -m decoder_graph --cuda-index 0 --size 200m --pairs 4 --repeats 2
```

Only a successful check prints aggregate JSON. A capture error, OOM, numerical
mismatch or RNG change fails the run. No device performance is claimed here.

## What changes

[Replay](body.py) captures a complete deterministic forward and first derivative
on a dedicated CUDA stream after three VJP warmups. Both paths use uncached BF16
autocast, FP32 masters, the same shared layout and PyTorch eager kernels. The
first four differentiable inputs are the already shifted hidden state, linear
memory and two historical bank tensors. The cosine, sine, three layout tensors
and supplied output gradient also refresh on every call. The synthetic banks
exercise absent and present memory. They are independent fixtures without a
learned retrieval trajectory. Every parameter must receive a derivative.
The output includes hidden states, final detached mass and all gradients.
The unused routing anchor is discarded, as in the lexical objective.

Graph replay checks the parameter addresses and input metadata. Copies into
static buffers and copies of all returned tensors are timed. Eager returns its
own fresh tensors directly. One process exclusively owns the decoder, graph,
device and stream. No overlapping calls, hooks, manual storage edits, higher
derivatives or stochastic layers are supported.

[Checks](check.py) keep result A alive through B, change the cotangent alone,
and repeat A. The two cases change the absolute rotation, history and layout.
Require exact finite values for both paths before and after active clipping
and two body-only AdamW updates. Use the trainer's weight-decay grouping and
fixed 0.0003 rate, fused on CUDA. Restore step one in place and repeat step
two against the uninterrupted eager endpoint. CPU and selected CUDA RNG states
must agree with the starting states. The optimizer and restoration run outside
timing. Restoring into different parameter storage requires fresh capture.

## Interpretation

[Timing](measure.py) uses three paired warmup cycles before alternating which
path goes first in each pair. Each window repeats A then B. The event interval
measures the stream span, including possible launch gaps. Wall time includes
dispatch and waiting for the end event. Ratios divide eager time by graph time
within each pair. A ratio above one favors replay. These short paired windows
on two repeated inputs are descriptive. Setup includes additional warmup and
capture. Allocator peaks cover an eager-only warmup before capture, graph setup,
each paired window and numerical verification separately. The graph pool stays
resident during both paired arms. Allocator peaks exclude external board usage.

The timed unit has no segment checkpoint or rematerialization. It combines
forward and backward with an explicit upstream gradient in one capture. A
training forward would need the later loss gradient, separate graph lifetimes
for replay, and a verified bridge to autograd and DDP. Replacing a checkpointed
call with this detached VJP would break training. Excluded work includes the
writer, teacher, state loop, layout preparation, copy adjustments, vocabulary,
loss, optimizer and collectives. These timings cannot establish a 131K update
rate, memory fit, budget feasibility or equivalence of a training release.

## Local result on January 1

The tiny CPU fixture passed all four [tests](tests/test_graph.py) under uncached BF16 with one thread. The [result](cpu.json) covers 37,280 decoder parameters. The two preclip norms were 11.84167 and 13.74753. Weights and both moments agreed after reloading the first step and repeating the second. The CPU mirror exercises buffer handling and stale-output checks. It does not exercise CUDA capture, launch latency or GPU memory allocation.

One 131,072-position update has two rows on each of eight ranks. At 4,096 positions per segment that means 64 segments per rank. Visiting 28 decoder layers twice per segment would call 3,584 layer bodies per rank. This arithmetic motivates a launch-overhead measurement. The captured operation has a different lifetime from the full training graph. The separate [device arithmetic check](../generated_device/README.md) has no decoder graph enabled.

The separate [full-shape CPU check](shape.py) uses generated 4,096-position inputs. The [two forward passes](full_shape.json) each returned finite hidden states and attention mass from the 134,730,880-parameter decoder. This excludes the rest of the 200M model. Only the small fixture ran backward and optimizer replay.

```sh
CUDA_VISIBLE_DEVICES='' python -B -m decoder_graph.shape | cmp - decoder_graph/full_shape.json
```
