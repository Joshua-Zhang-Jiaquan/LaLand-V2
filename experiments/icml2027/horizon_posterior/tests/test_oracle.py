"""Independent rational sequence products on a generated three-symbol alphabet."""
from fractions import Fraction as F
from math import exp, log, prod
from unittest import TestCase

from horizon_posterior import State


ROWS = (
    (),
    ((520196, 1, 4), (300004, 0, 6), (99, 0, 7)),
    ((520200, 1, 15), (258052, 1, 13), (80, 2, 8)),
    ((520197, 1, 16), (258062, 2, 16), (30, 2, 16)),
    ((520195, 1, 12), (258051, 0, 12), (16, 2, 16)),
    ((520250, 1, 8), (500200, 2, 8), (200010, 1, 8), (500, 0, 7)),
)


def expert(p, row, start):
    # Rebuild from the full absolute postings. Do not call crop or winners.
    counts = [0, 0, 0]
    best = 3
    for pos, token, length in row:
        kept = min(pos - start, length)
        if kept < 4 or kept < best:
            continue
        if kept > best:
            counts = [0, 0, 0]
            best = kept
        counts[token] += 1
    if not sum(counts):
        return p
    return tuple((n + F(c, sum(counts))) / 2 for n, c in zip(p, counts))


def mix(weights, rows):
    return tuple(sum(x*y for x, y in zip(weights, col)) / sum(weights) for col in zip(*rows))


class RationalProducts(TestCase):
    def test_exhaustive(self):
        """All 18³ row/outcome paths. Reconstruct full probability vectors before observation."""
        seen = 0

        def visit(state, p_mass, q_mass, evidence, cumulative):
            nonlocal seen
            if state.count == 3:
                seen += 1
                return
            p = tuple(F(v, 6) for v in ((1, 2, 3), (3, 1, 2), (2, 3, 1))[state.count])
            mass = tuple((p_mass + q) / 2 for q in q_mass)
            top = (sum(mass)/3, prod(sum(group)/3 for group in evidence))
            for row in ROWS:
                idx = (0, 1, 2, 3, 3, 2)[ROWS.index(row)]
                q = tuple(expert(p, row, start) for start in (520192, 258048, 0))
                child = tuple(mix((p_mass, q_mass[j]), (p, v)) for j, v in enumerate(q))
                outer = (mix(mass, child), mix(evidence[idx], child))
                want = (*child, mix((1, 1, 1), child), *outer, mix(top, outer))
                pred = state.predict(row)
                self.assertEqual(pred.bin, idx)
                for m, probs in zip(pred.mixtures, want, strict=True):
                    self.assertEqual(tuple(sorted(dict(m.extra))), tuple(k for k, _ in m.extra))
                    self.assertLessEqual(len(m.extra), 4)
                    inc = {k: exp(v) for k, v in m.extra}
                    self.assertAlmostEqual(exp(m.neural) + sum(inc.values()), 1., places=13)
                    for t, expected in enumerate(probs):
                        self.assertAlmostEqual(exp(m.neural)*float(p[t]) + inc.get(t, 0.),
                                               float(expected), places=13)
                for t in range(3):
                    nxt, losses = pred.observe(t, -log(p[t]))
                    for value, probs in zip(losses, want, strict=True):
                        self.assertAlmostEqual(value, -log(probs[t]), places=12)
                    total = cumulative + losses[-1]
                    newp = p_mass*p[t]
                    newq = tuple(a*b[t] for a, b in zip(q_mass, q))
                    self.assertLessEqual(total, -log(max((newp + a)/2 for a in newq)) + log(6) + 1e-12)
                    self.assertLessEqual(total, -log(newp) + log(4) + 1e-12)
                    bins = list(evidence)
                    bins[idx] = tuple(a*b[t] for a, b in zip(bins[idx], child))
                    visit(nxt, newp, newq, bins, total)

        visit(State(), F(1), (F(1),)*3, ((F(1),)*3,)*4, 0.)
        self.assertEqual(seen, 18**3)
