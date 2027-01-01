"""Generated state-level regressions for tiny component deficits and remaining budgets."""

from decimal import Decimal, localcontext
import unittest

from mass_floor.reader import State

# Both histories give the same point mass after merging two distant/near hits.
# Feed postings directly so that only the posterior state can change the answer.
ROW = ((90, 7, 8), (14, 7, 8))
CUT = 40
TOL = 2e-10


def expected(logits, hit):
    """Direct probabilities for two predictions around one accepted token."""
    with localcontext() as ctx:
        ctx.prec = 128
        left, right, budget_odds = (Decimal.from_float(z).exp() for z in logits)
        allowance = (1 + budget_odds).ln()

        def vote(odds):
            return odds / (2 * (1 + odds))

        def coefficients(a, b, s):
            # The only components are the neural prediction and the unit vote.
            gap = max((b - a) / (1 - a), (a - b) / a)
            alpha = min(Decimal(1), (1 - (-s).exp()) / (2 * gap))
            return gap, alpha

        a, b = vote(left), vote(right)
        gap, alpha = coefficients(a, b, allowance)
        p = Decimal(-4).exp()
        y = int(hit)
        near = (1 - a) * p + a * y
        far = (1 - b) * p + b * y
        observed = (1 - alpha) * near + alpha * far
        updated = min(Decimal(2).ln() / 4, allowance + (observed / near).ln())
        # Update both posterior odds in probability space, before conversion to float.
        evidence = (p + y) / (2 * p)
        _, following = coefficients(vote(left * evidence), vote(right * evidence), updated)
        return tuple(map(float, (gap, alpha, updated, following)))


class CloseCoefficients(unittest.TestCase):
    def check_state(self, logits, hit):
        gap, alpha, remaining, following = expected(logits, hit)
        pred = State(*logits).predict(ROW, CUT)
        self.assertAlmostEqual(pred.alpha, alpha, delta=TOL)
        self.assertAlmostEqual(pred.gap, gap, delta=TOL)
        self.assertGreater(pred.gap, 0.0)
        updated = pred.observe(7 if hit else 6, 4.0)[0]
        self.assertAlmostEqual(updated.allowance, remaining, delta=TOL)
        self.assertGreater(updated.allowance, 0.0)
        # Small absolute errors in the budget are visible in the next mixture weight.
        # An accepted match extends both hits. A miss starts a fresh short key.
        row = ((91, 8, 9), (15, 8, 9)) if hit else ((103, 8, 4),)
        self.assertAlmostEqual(updated.predict(row, CUT).alpha, following, delta=TOL)

    def test_near_equal_and_saturated_children(self):
        for a, b, logit in (
            (0.0, 2.0**-25, -20.0),
            (0.0, 2.0**-45, -34.0),
            (18.0, 19.0, -19.0),
            (40.0, 41.0, -41.0),
        ):
            for logits in ((a, b, logit), (b, a, logit)):
                for hit in (False, True):
                    with self.subTest(logits=logits, hit=hit):
                        self.check_state(logits, hit)

    def test_hit_replenishes_tiny_allowance(self):
        # The initial alpha is already accurate with ordinary logs. Subtracting
        # the two rounded NLLs can erase the gain and break the next prediction.
        self.check_state((-40.0, -39.0, -41.0), True)
