# F2 prompt and active-slot capture

Wrap one fresh [prepared F2 cursor](../frozen_reader/README.md) while the
caller owns the CPU inference, BF16 autocast and pool contexts.

```python
from sketch_neural import Capture

with pool.reader() as cursor:
    reader = Capture(cursor)
    prompt_bits = reader.prefill(prompt)
    for _ in range(256):
        emission, bits = reader.emit()
        word = choose(emission, bits)
        reader.accept(word)
```

Supply 3,840 clean local IDs. The cursor receives one full 120-block
preparation at offset zero and one autoregressive denoise. Its clean
carry and position are installed once. The returned array of shape
`(3840, 640)` stores the leading decoder channels rounded to BF16 and
viewed as uint16. Writer states are never exposed as prediction states.

The [decoder](../architecture/decoder.py) right-shifts the clean block
internally with a mask at slot zero. Its triangular mask allows the
diagonal because the input has already shifted. Memory reads stop at the
preceding block. The alignment features use previous slots and the last
completed page. The causal interpretation depends on those F2 semantics.

Each native emit starts with a masked current slot and masked future slots.
A temporary view of the request's own network checks that the logits input
points to the active denoise slot. The full 672 channels reach the native
head. Only the leading 640 channels enter the separate `(1, 640)` copy.
The view is removed in a finally block. No shared hooks or profiler are
installed. Accepting slot 31 advances the ordinary block carry. Closing
the request never accepts a pending token.

From `experiments/icml2027` run the NumPy stubs and, separately, the
generated CPU F2 fixture when there is enough host memory.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s sketch_neural/tests -v
python -B -m sketch_neural.tests.model_fixture -v
```

The generated model uses width 32 and 96 text IDs only in the test.
It compares ordinary clean carries, native emission bytes and independent
masked active states. Suffix edits and within-block masking test prefix
isolation. The generated checks establish no equivalence between different
prefill tilings and provide no model quality or speed estimate.
