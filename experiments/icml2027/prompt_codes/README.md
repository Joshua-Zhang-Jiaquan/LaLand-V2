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

## Result with the scoring heads fixed

[All nine contrasts](TABLES.md) · [Fit record](registration.json) · [Training validation](training-validation.json) · [Development record](result.json)

The additional history improved the inferred keys. On the 48
training-validation histories, the three-stage encoder PS agreed
with the neural key on 69.91% of bits, compared with 66.15% using
only the preceding token. The two complete fits produced identical
tables. Of 3,096,576 fitting prompt positions, 765,336 contained an
ID without a dedicated slot. These IDs shared slot zero.

On 64 familiar development histories the agreement fell to 67.36%
and 64.27%, respectively. The comparison uses the same final 256
supplied tokens in each history. Lower loss is better.

| Reader | Mean loss in nats | Correct out of 16,384 |
|---|---:|---:|
| GL, lexical lookup | 3.004065 | 7,522 |
| GS, local neural prompt keys | 2.974253 | 7,597 |
| P1, last token alone | 3.083070 | 7,288 |
| PS, three lag ranges | 3.063221 | 7,339 |
| B, rotated PS bits | 3.143221 | 7,129 |
| PR, second query with revised address | 3.063767 | 7,311 |

PS gained 0.019849 nats over P1 and 0.080000 over B. Both joint
intervals exclude zero. **PS still lost to lexical lookup** by 0.059156
[0.025485, 0.092827] and to GS by 0.088969 [0.049676, 0.128261].
It lost 183 and 258 correct predictions respectively. Changing
the query changed the returned positions on 12,440 rows. Neither
comparison of revised addresses established a loss benefit.
The registered timing trial stays closed.

All 70 causal edits preserved the predictions through the edited
position. Every loss before an edit also matched. Replaying the
encoded histories and the original three controls reproduced all
arrays. Two reductions agreed byte for byte. Independent resampling
counts reproduced all nine effects within 7 × 10⁻¹⁷. These results
concern a direct replacement with heads trained on the earlier
neural keys. Training the head on the inferred keys is a separate
experiment.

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
