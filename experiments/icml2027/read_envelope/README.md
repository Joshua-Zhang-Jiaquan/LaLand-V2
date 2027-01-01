# What can another query change in a fixed linear memory?

One distinction matters for the design of the next loop. **A second query can redistribute the mass of a linear read only within a fixed set of possibilities.** An exact sparse lookup has a separate path to a particular page. The result below puts an upper bound on how many pages can receive a large fraction of a linear read, even if the reader could choose ideal queries.

At the last block of a 524,288-position example with all three exact pages present, at most **2,304 of 32,763 background pages** can individually reach 10% of the raw linear mass in any one head in the 200M design. Each page can choose its own query. Ten percent is an illustration. The [schedule table](TABLES.md) also shows 1%, 5% and 25%.

This is a property of the positive kernel in exact arithmetic. It says nothing by itself about answer accuracy, reading a distributed signal, the size of a residual after a learned projection, or the benefit of additional computation. A small coefficient may carry useful information. The bound does not apply to the pointer or exact attention.

The [standalone explorer](view.py) displays all five widths with either fixed or changing lexical exclusions. Its eight views contain precomputed rational bounds. Generate it offline with `python -BS -m read_envelope.view > linear-read-limits.html`. The controls need no JavaScript or network access.

## What is held fixed

Take one prefix and one KV head. For page $i$ and feature $j$, let $x_{ij}$ be the sum of key-feature mass over that page. Let $q_j$ be the feature of a query, and $E$ a set of excluded pages. Require nonnegative features and positive total mass on the included pages. The page's share of the ordinary normalized linear read is

$$
a_i(q,E) =
\frac{\mathbf 1\{i\notin E\}\sum_j q_j x_{ij}}
{\sum_{\ell\notin E}\sum_j q_j x_{\ell j}}.
$$

The [feature map](../../hl-block200/model.py) concatenates softmax of each logit vector and its negative, times a common positive scale. The [writer](../architecture/network.py) accumulates one matrix per KV head. For a fixed prefix, the [partition](../architecture/memory.py) leaves out the latest page and up to two historical pages from the linear bank. The [F2 reader](../cycle_four/reader.py) uses the same partition for both queries. The [normalized read](../iterative/reader.py) precedes the signed correction, output gates and normalizations.

The full planning read also covers pages outside the background bank. Adding positive mass to the denominator can only reduce the share of a given background page at a fixed query. The envelope already includes all queries. Query heads sharing the same KV state do not create additional banks. A new prefix or a changed write matrix requires its own analysis.

## A bound that is independent of the number of queries

Remove all permanently excluded pages first. There are $N$ eligible pages, $H$ KV heads with distinct banks and $D$ features in each head. Allow up to $k<N$ additional exclusions chosen separately for every query. Let $0<\tau\le1$. A page qualifies if it can attain $a_i\ge\tau$ for **any** head, slot, query or permitted exclusion, while remaining in the linear read.

For feature $j$, set aside its $k$ largest page masses, breaking ties arbitrarily. Let $T_j$ be the remaining sum. Every permitted denominator for that feature is at least $T_j$. Outside its set-aside pages the feature's normalized share on page $i$ is therefore at most $x_{ij}/T_j$. If $T_j=0$, only set-aside pages can have positive mass in that column. The normalized read is a convex combination of these column shares with weights proportional to the query feature times the included column sum. A qualifying page must reach the threshold in at least one column.

Outside the $k$ largest entries, the upper bounds for a given feature sum to one when $T_j>0$. At most $\lfloor 1/\tau\rfloor$ can reach the threshold. With strictly positive page features and $N-k>1/\tau$, equality for $1/\tau$ entries would leave no mass for the remaining entries. Use $b=\lceil 1/\tau\rceil-1$ in that case, and $b=\lfloor 1/\tau\rfloor$ otherwise. A union bound gives

$$
\#\{\text{qualifying pages}\}\le \min\{N,HD(k+b)\}.
$$

For the actual shared F2 partition take $k=0$ after excluding the three exact pages. Its two KV heads have 128 features each. The last block of 32 positions has $(524288-32)/16$ complete prefix pages. For a tenth of the mass, $b=9$. This gives $2\cdot128\cdot9=2304$. Changing the two lexical exclusions at every read gives the weaker bound with $k=2$.

### A second bound from rank

For one head, let $U$ be the union of its set-aside pages. There are at most $Dk$ of them. Let $A$ be its qualifying pages outside $U$. If $A$ is nonempty, take one witnessing query per member. Form the square matrix of query-page dot products restricted to $A$ and normalize each row to sum to one. Each row still has positive mass on its own page. The new denominator is at most its old denominator because each column of page features sums to at most $T_j$ on $A$. Each diagonal entry is therefore at least $\tau$, even if its witness excluded other members of $A$.

The two halves of every paired query have equal sums, so the query matrix has rank at most $D-1$. Row normalization preserves this rank upper bound. Every eigenvalue of a nonnegative row-stochastic matrix has modulus at most one, as follows by considering the largest absolute coordinate of an eigenvector. The trace is consequently at most the rank. Thus $|A|\tau\le D-1$. Also apply the bound $H(Dk+\lfloor(D-1)/\tau\rfloor)$ and take the smaller result.

## Exact supremum for the paired features

The [rational reference](./__init__.py) computes a sharper page-by-page diagnostic for small banks. It allows the underlying logits to be arbitrary finite real numbers. The actual RMS normalization and learned query generator further restrict them. The reference requires strictly positive page features. A general nonnegative extension must omit pairs with zero total mass for the chosen exclusions.

Write $D=2d$ with $d\ge2$, let $z_a=\exp(u_a)$, and separate each page row into $x_i^+$ and $x_i^-$. Drop the common feature scale. Multiplying every page's score by $(\sum_a z_a)(\sum_b 1/z_b)$ gives

$$
\sum_{a\ne b}\left(\frac{z_a}{z_b}+\frac{1}{d-1}\right)
(x_{ia}^+ + x_{ib}^-).
$$

To verify this identity, first expand the product over all ordered pairs. Each diagonal term has coefficient one. Summing the off-diagonal terms with weight $1/(d-1)$ reproduces the entire diagonal sum. All resulting coefficients are positive.

For a given page, the normalized score is now a weighted average of normalized off-diagonal pair scores. Its supremum is the largest such pair share. To approach a particular pair $(a,b)$, take $u_a=t$, $u_b=-t$ and all other logits zero as $t$ increases. For each pair and target page, remove the largest $k$ **other** pair scores from the denominator. Maximizing the resulting ratios gives the exact supremum for that page over all allowed exclusions and unrestricted logits. A supremum equal to the threshold may be unattainable at finite logits. Different pages can require different queries. The routine costs quadratic work in the head dimension per page before sorting, and is an offline reference.

## Checks and limits

From the experiment directory run the exact tests and reproduce the schedule table.

~~~sh
python -BS -m unittest discover -s read_envelope/tests -p test_bounds.py
python -BS -m read_envelope | cmp - read_envelope/TABLES.md
~~~

With the normal project imports and one CPU thread, run the synthetic FP32 comparison.

~~~sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -B -m unittest discover -s read_envelope/tests -p test_model.py
~~~

That comparison assigns a basis vector to each page's values. The resulting normalized vector directly exposes the page shares. It compares the actual additive scan, full read and surviving subtraction with the rational references under different exclusions. Rounding can make the two softmax sums unequal and FP32 cancellation can violate exact nonnegativity. Empty banks and numerical clipping need separate handling. No checkpoint, target label or evaluation split enters the calculation.

For the next experiment, keep separate controls for a second query on an unchanged bank and a second retrieval that changes which pages are read exactly. The first can change the representation. The second can put distant evidence into the exact path. Neither guarantees that the decoder uses the evidence.
