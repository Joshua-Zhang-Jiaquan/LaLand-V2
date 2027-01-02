# Crossed-history loss comparison

From `experiments/icml2027`, supply the aggregate returned by `crossed_history.summarize`.

~~~python
from crossed_history_plot import svg, html

figure = svg(mid)
page = html(mid)
~~~

Both functions return text. They use only the Python standard library and write no files. The standalone HTML includes the SVG, a compact layout for narrow screens, a glossary and an expandable table with unrounded values. The caller authenticates the input panel and forecasts.

Each row shows left loss minus right loss in nats per target. The shared axis covers zero and all twelve simultaneous 95% intervals. Local, archived and rotated paths share the 4K neural input and 16K lexical history. The rotated archive is a placebo. In row 9, positive values favor the full reader. The stated tolerance requires a varying contrast and an upper bound strictly below 0.05. This check alone cannot establish equivalence.

The renderer checks row order, mean differences, joint interval arithmetic and the five decisions. It does not repeat the bootstrap. Run the fabricated-only tests with

~~~sh
python -BS -m unittest discover -s crossed_history_plot/tests -v
~~~
