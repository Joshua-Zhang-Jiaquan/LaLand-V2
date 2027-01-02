# View the short-key comparisons

Rebuild the two-panel development report from [the five shared-text
readers](../backoff_shared/TABLES.md) and [the four packed-history
controls](../backoff_state/TABLES.md). The renderer runs both public
validators with pinned file hashes. The domain choices affect only the
shared-text table. The nine rows in the CSV retain both joint and
pointwise intervals and the original units.

Run from the experiment root using the Python standard library.

```sh
python -BS -m unittest discover -s backoff_report/tests -q
python -BS -m backoff_report html > short-keys.html
python -BS -m backoff_report csv > short-keys.csv
```

Open the HTML locally. All values, controls and styling are embedded.
Links to the source tree require repository access. Both panels use
development data and the 524K panel reuses existing likelihoods. No
new model call, test case or training comparison enters the report.

## Ordinary text and CPU time

[Ordinary development](../ordinary_backoff/TABLES.md) · [Vote support](../repeat_contribution/TABLES.md) · [Generated timing](../adaptive_latency/TABLES.md)

The second view keeps 240 documents separate from the 16-source panel.
Switch domains to inspect the six loss and perplexity estimates. The vote
breakdown uses a common 4K neural window. The simultaneous intervals cover
only the four pooled comparisons. The generated request trial has separate
units and its own paired timing interval.

```sh
python -B -m unittest discover -s backoff_report/tests -q
python -B -m backoff_report.ordinary html > ordinary-f2.html
python -B -m backoff_report.ordinary csv > ordinary-f2.csv
```

Only the CPU time ratio has a registered interval. The wall clock ratio is descriptive.
The ordinary timing validator uses NumPy. The exported document needs no
network or script execution to switch domains. The CSV contains 30 loss
estimates, 20 contrasts, 15 contribution rows and two timing ratios. All
source files are verified before either export.
