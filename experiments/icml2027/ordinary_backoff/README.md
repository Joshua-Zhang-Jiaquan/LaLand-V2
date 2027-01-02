# Ordinary F2 likelihoods with short and extended sparse history

[Prospective protocol](DESIGN.md) · [Capture](../ordinary_terms/README.md) · [Four-key control](../copy_path/DESIGN.md) · [Shared model panel](../backoff_shared/TABLES.md)

The sparse experiment replays the 4K native likelihoods on each source.
A history of 16K supplies the wider index. The only neural 16K scores are the
[earlier endpoint means](../endpoint_correction/TABLES.md). Matching the
shorter-key scores on the earlier 16 sources would be insufficient for a
transfer conclusion. The shared sources are excluded after verifying the
two archived controls, even though the shared and ordinary targets differ.

## Reproduce from the private archive

From `experiments/icml2027`, use the historical CPU environment and paths
from the capture. No model is constructed by this command. The input term
receipt is the entire private archive commitment. The result digest is for
an aggregate containing no per-source scores or input text.

~~~bash
python -B -c 'from historical_reader import launch; import sys; launch(["-m","ordinary_backoff.run",*sys.argv[1:]])' \
  --pilot "$PILOT" --root "$ROOT" --private "$PRIVATE" --receipt "$RECEIPT" \
  --endpoint "$ENDPOINT" --shared "$SHARED" --primary "$PRIMARY" --base "$BASE" \
  > "$RESULT"
python -BS -m ordinary_backoff.table "$RESULT" --sha256 "$RESULT_SHA256"
~~~

The public verifier checks source and parent commitments, units, dimensions,
mixture bounds, support, counts by sign, consistency of means and block
positions, simultaneous intervals and decisions. Resampling and posting
order require the authenticated terms and source sequences. Measure work
and memory separately before using a policy for generation.

~~~bash
python -B -m unittest discover -s ordinary_backoff/tests -v
~~~
