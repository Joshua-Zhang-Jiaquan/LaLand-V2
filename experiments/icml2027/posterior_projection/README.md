# Predicting with a constrained sparse posterior

## Step 11,650 on constructed histories

The [development comparison](DEVELOPMENT.md) gives the projection a gain of −0.000029 nats per target over the matched scalar control. The simultaneous band [−0.015337, +0.015280] spans zero. No superiority claim follows for projecting individual sparse weights. The average gain over the near posterior changes sign after removing the three strongest gains.

~~~sh
python -BS -m posterior_projection.table posterior_projection/development.json \
    --sha256 c4d33049d30f3ce85d609f24b96af4208e0b0f7a6fa502bfd92f26992435483e | cmp - posterior_projection/DEVELOPMENT.md
~~~

[Design and decision criteria](DESIGN.md) · [Prediction](reader.py) · [Paired analysis](analysis.py) · [Source verification](run.py)

The full suffix predictor can help a few examples while assigning too little probability to recent matches. We project the *uncapped posterior* onto a set of distributions that preserve a minimum share of the near predictor's component weights. This uses one unchanged neural forecast and a single lookup with at most four successors. The line control scales every correction by the same fraction. The projection can preserve one local component while reallocating mass between others.

The implementation operates in log space. Construct a fresh `Reader()` for each independent episode, call `predict(postings, cut)` on the visible prefix, and take the resulting `distribution`. The postings are the output of the [existing suffix index](../suffix_cache/index.py). The cut is the zero-based start of the near scope in the index. After a token is observed, pass its ID and the original neural negative log likelihood to `forecast.observe`. Keep the returned reader and append the token to the index before the next lookup. Each update of the posterior depends only on accepted tokens.

The projection is optimal for one conditional component objective. It may coincide with the line control, especially when only one old continuation competes with the neural component. It may also spend allowance on the wrong token before useful evidence arrives. The span bound does not promise a mean improvement. Neither the computational complexity of five weights nor the use of a shorter neural prompt establishes a latency saving.

## Checks

Run from the experiment directory with the project packages on the Python path and one CPU thread.

~~~sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s posterior_projection/tests
~~~

The tests compare the active-set calculation against enumerating every free face in 400 generated examples. They also check every subinterval of two 256-target sequences, future-label isolation, zero-mass and duplicate components, extreme log probabilities, exact ties and the resampling of whole pairs.

## Reproduction

The private replay takes the same arguments as the [component floor](../mass_floor/README.md). Supply its externally verified report and digest before selecting a mode. It runs that earlier analysis unchanged apart from an observer, checks equality of the entire parent report and independently checks each reused aggregate and selected target probability. Do this twice and require identical output. Private sources, scores and the external digest verification stay outside the repository.

~~~sh
projected_replay() {
    python -B -c 'from historical_reader import launch
import sys
launch(["-m", "posterior_projection.run", *sys.argv[1:]])' \
      --root "$ROUND_FOUR" --pilot "$PILOT" \
      --verified "$FLOOR_REPORT" --expected "$FLOOR_PIN" "$@"
}

projected_replay training --archive "$EARLY" "$LATE" > "$OUTPUT"
~~~

For the 262K development comparison use the verified development parent and its short-reader archive after successful eligibility. No new neural pass is involved.

~~~sh
projected_replay development --private "$SHORT_ROWS" --archive "$SHORT_REPORT" \
    --receipt "$SHORT_RECEIPT" --boundary "$BOUNDARY" --chain "$CHAIN" \
    --pin "$SHORT_PIN" > "$OUTPUT"
python -BS -m posterior_projection.table "$OUTPUT" --sha256 "$OUTPUT_PIN"
~~~

The renderer also requires the matching public parent in `mass_floor/`. No result from this package can admit a new training stage or access a sealed panel.

## What happened on training histories?

The [131K rehearsal](TRAINING.md) used 36 reciprocal pairs at F2 step 11,394. The projection reduced mean loss by 0.00551 nats against the near predictor. Eleven pairs improved and 24 worsened, with one tie. Removing the three biggest improvements left 0.00188. The largest intact span penalty was 0.17324 nats, below the quarter-bit allowance. Sixteen recipients exceeded that allowance with the unconstrained predictor, whose mean loss was 0.00224 lower.

The projection's gain over the matched scalar control was −0.00016 nats with a simultaneous 95% band from −0.00456 to +0.00423. The simpler component floor and the cap alone also had lower point losses. This supports retaining the simpler controls. The near and shortened histories coincide during this rehearsal, so the positive contrast against both is one piece of evidence. Development uses different scopes.
