# Supplying local prompt keys from token IDs

[Protocol and decisions](DESIGN.md) · [Fit](fit.py) · [Blocked encoder](encode.py) · [Prediction](panel.py) · [Paired evaluation](report.py)

The [earlier reader](../sketch_service/README.md) took about eight
seconds of median process CPU time to prepare a prompt when it needed
3,840 pre-emission hidden states. The lexical reader prepared the
same prompt in about 0.14 seconds. Removing those states and
[starting local memory empty](../stream_keys/README.md) hurt prediction.

This experiment keeps the prompt in memory. It predicts an address
from up to 16 previous token IDs using three short sums of learned
vectors. When active decoding begins, the original neural query
searches the resulting index. The token at an address cannot affect
the key under which that token was stored.

## Reproduction

Run from the repository root with NumPy, pytest and a C++17 compiler.
The examples in the tests use generated inputs.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider \
    experiments/icml2027/prompt_codes/tests
```

In the authorized training environment, supply a fresh iterable of
ordered fitting histories at each call. Expose only the 16,128 prompt
IDs and their pre-emission states to the fitting function below.

```python
from prompt_codes import fit, panel, report

def factory():
    for ids, states in fitting_prompts():
        _, teacher = transform.apply(states, suffix=len(ids))
        yield ids, teacher

slots, table = fit.fit(factory)
```

Each teacher vector has 64 components clipped to ±4. Fit the map
twice and check the two outputs byte for byte. Use
`panel.codes_for(local_prompt, slots, table)` for the 48-history
training-validation check. The local prompt contains only the
3,840 most recent IDs. Freeze these results before development.

With the authenticated 16K ID sequence, the 4K decoder's trace and
the original L, S, F and R heads, prepare predictions as follows.

```python
p = panel.prepare(words, active_states, trace, transform, weights, slots, table)
outcomes = p.observe(words, trace)
```

`active_states` holds exactly the 256 pre-emission continuation
states, each of width 640. The inferred paths accept no neural
prompt states. Generate the GS and GR controls separately using
[the original 4K reader](../sketch_local/__init__.py). Verify the
GL forecasts agree. Supply complete 64 × 256 matrices of FP64 loss
and Boolean correctness per path plus the integer group matrix to
`report.summarize(loss, hit, groups)`, then `report.render`. All
tests use previously observed development inputs. The full recipe,
including the prefix edits, is in the [protocol](DESIGN.md).

## Cost boundary

The three signed 16-bit tables occupy 1,572,864 bytes. The direct
slot map adds 496,140 bytes. Both are shared. For an isolated path
the encoder produces 30,720 bytes of prompt keys. The underlying
reader separately owns its index and word statistics. The blocked
encoder keeps at most 4,096 output rows and 15 additional input
positions in a scan. The reference and evaluation paths retain more
arrays to check all variants.

Each new active key still comes from the neural model. A positive
offline result would warrant timing actual prompt preparation,
queries, commits and release together. No speedup is assumed.
