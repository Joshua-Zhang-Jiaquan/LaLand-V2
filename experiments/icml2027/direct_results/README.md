# Independent checks on the S17 fallback

[Answer results](../../../results/icml2027/screens/DIRECT-MATCH.md) · [Independent verifier](answers.py) · [Test cases](tests/test_answers.py)

From the repository root run with the Python standard library.

```sh
cd experiments/icml2027
python -B -S -m direct_results.answers
python -B -S -m unittest discover -s direct_results/tests -p 'test_answers.py'
```

Both public byte digests and all twelve CPU tests passed. The independent calculation uses no training code, private files or original scorer. It reconciles the margins within and across reported groups, including the 1,999-token weighted linked answer NLL. The 301 linked successes with singleton and joint match query by query according to the paired win and loss counts. Singleton increased mean linked answer loss by 0.003799 nats. The comparison gains 19 original keys in English and 16 in Chinese. There are no regressions or removed hits.

For this specific result the empirical distribution of a signed original-key gain in one language is Bernoulli. The two rates are 19/20 and 16/20. Each stratified resample draws 20 keys with replacement per language. Convolving the two binomial laws gives the discrete 2.5th and 97.5th percentiles at 31/40 and 39/40. This reproduces the observed bootstrap endpoints of +77.5 and +97.5 percentage points. It also checks the reported single-key exact margins and contrasts where all paired changes run in one direction.

The calculation verifies these particular discrete endpoints. Draws on other samples can differ from exact percentiles. Rounded public margins alone could not recover every linked document outcome or authorize a trained model. The check covers generation only. Ordinary language, full execution and generalization require separate evidence.
