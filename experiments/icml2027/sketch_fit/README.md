# Six fixed fits on the F2 training histories

[Study](../sketch_trial/DESIGN.md) · [Fitting code](../sketch_trial/training.py) · [Receipt format](../sketch_shards/README.md) · [Frozen report](frozen.json)

The backbone is frozen F2 at step 11,778. Every history has 16,384 tokens. Only the first 16,128 positions of the 192 fitting histories supplied the projection and word counts. This gives 3,096,576 prompt tokens and 49,152 supervised next-token targets for each full fit. The last 48 histories supply 12,288 training-validation targets. There was no selection among the readers.

## Training validation

Each row reports loss per target in nats. Fixed and broken count changes to greedy correctness against the same native F2 prediction. The native row includes the original learned pointer.

| Reader | Loss | Greedy hits | Accuracy | Fixed | Broken | Loss saved vs native |
|---|---:|---:|---:|---:|---:|---:|
| Native | 3.8603077 | 4,263 | 34.692% | 0 | 0 | +0.0000000 |
| L · Lexical | 3.6434935 | 4,645 | 37.801% | 672 | 290 | +0.2168142 |
| S · Single search | 3.6260683 | 4,706 | 38.298% | 730 | 287 | +0.2342394 |
| F · Same query | 3.6221541 | 4,681 | 38.094% | 718 | 300 | +0.2381536 |
| R · Revised query | 3.6209314 | 4,678 | 38.070% | 723 | 308 | +0.2393763 |

F and R both execute S and have the same upper limit of 96 postings. The second search in R revises the query using S. The revised key differed on 9,800 of 12,288 predictions. The training-validation loss difference F minus R was +0.0012227. The registered decision uses a separate development comparison. These training figures carry no inference about unseen histories.

## Fitting

All six zero-initialized 40-parameter fits used the same L2 penalty of 0.0001. S_even generated the feedback inputs of odd fitting documents and S_odd those of even documents. S trained on all 192 generates the feedback at validation. The candidate counts include the native offers and deduplicate repeated IDs.

| Fit | Histories | Candidate entries | Iterations | Evaluations | Loss | Penalized loss | Max abs. gradient | Adjusted | Max repair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L | 192 | 878,241 | 251 | 278 | 3.52853139 | 3.53610864 | 1.74e-07 | 0 | 0 |
| S | 192 | 1,631,569 | 264 | 286 | 3.50565162 | 3.51600179 | 2.253e-07 | 0 | 0 |
| S_even | 96 | 812,452 | 264 | 290 | 3.49529281 | 3.50565084 | 2.178e-06 | 0 | 0 |
| S_odd | 96 | 819,117 | 282 | 316 | 3.51537477 | 3.52577959 | 1.536e-07 | 0 | 0 |
| F | 192 | 2,311,946 | 285 | 312 | 3.49855762 | 3.50963809 | 3.085e-07 | 0 | 0 |
| R | 192 | 2,313,804 | 282 | 307 | 3.49840128 | 3.50948793 | 5.296e-07 | 0 | 0 |

The two fold models changed the key for 40,273 of 49,152 fitting positions. A changed key alone need not alter the candidate set or its best token.

## Validation work and zero correction

Counts cover all 48 validation documents. The index holds 7,424,072 bytes per request. This excludes neural computation and other buffers. The zero correction uses the recorded native scores to identify ranking changes from ties and score rounding.

| Reader | Postings | Unique positions | Distinct words | Candidates | Max per target | Repairs | Max repair | Clipped | Zero ties | Rounded | Zero clipped | Max zero loss error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L | 94,783 | 78,934 | 53,402 | 219,591 | 33 | 0 | 0 | 0 | 191 | 0 | 0 | 0 |
| S | 388,081 | 354,578 | 271,883 | 416,080 | 57 | 0 | 0 | 0 | 191 | 0 | 0 | 0 |
| F | 687,532 | 620,840 | 462,192 | 593,747 | 81 | 0 | 0 | 0 | 191 | 0 | 0 | 0 |
| R | 702,533 | 625,479 | 463,601 | 594,626 | 81 | 0 | 0 | 0 | 191 | 0 | 0 | 0 |

## Recheck the release

The training freeze has SHA-256 `2805055a35a59dad8fe65211799d4a41556dc6c00948c544d65b49da75443972`. The receipt contains summary statistics and digest commitments only. Per-document traces, titles, coefficient vectors and labels stay in the private training store. Run the following checks from `experiments/icml2027`.

~~~sh
python -BS -m sketch_fit.report | cmp - sketch_fit/README.md
python -BS -m unittest discover -s sketch_fit/tests -v
~~~
