import unittest
from gate_margins import WIDTHS, DOMAINS, explain


def report(span, score=1, regions=14, hits=5, removed=3):
    trials = []
    domains = {}
    for d in DOMAINS:
        row = dict(short=dict(nll=score), long=dict(nll=1))
        if d in ("english", "chinese"):
            counts = dict(
                region_hit=regions,
                candidate_hit=15,
                shortlist_hit=13,
                hit=10,
                exact=hits,
                removed=removed,
            )
            trials.extend(
                dict(
                    domain=d,
                    id=i,
                    gap=262145,
                    **{k: int(i < v) for k, v in counts.items()},
                )
                for i in range(20)
            )
            row.update(**counts, net=hits - removed, min_gap=262145)
        domains[d] = row
    return dict(
        span=span,
        world=8,
        retrieve=True,
        decoder="ar",
        split="development",
        domains=domains,
        trials=trials,
        promotion=True,
    )


def evaluate(step, x, primary, probe=None, extra=None):
    refs = {
        i: report(w, score=1 if i == 8834 else 1.5)
        for i, w in WIDTHS.items()
        if i < step
    }
    x["promotion"] = primary and extra is not False
    return explain(
        x,
        probe,
        refs,
        dict(step=step, primary=primary, probe_131072=extra, passed=x["promotion"]),
    )


class Domains(unittest.TestCase):
    def test_boundary(self):
        for step in list(WIDTHS)[1:]:
            extra = step in (10882, 11650)
            y = evaluate(
                step,
                report(WIDTHS[step], score=1.02),
                True,
                report(131072) if extra else None,
                True if extra else None,
            )
            self.assertTrue(y["passed"])
            row = y["primary"]["domains"]["english"]
            self.assertEqual(
                [row[k] for k in ("room", "region_room", "net_room")], [0, 0, 0]
            )
            self.assertEqual(row["reference"], 8834)

    def test_extra_can_fail(self):
        for step in (10882, 11650):
            secondary = report(131072, removed=4)
            secondary["domains"]["qa"]["short"]["nll"] = 1.02001
            y = evaluate(step, report(WIDTHS[step]), True, secondary, False)
            self.assertFalse(y["passed"])
            self.assertEqual(
                y["extra"]["failed"], ["english.net", "chinese.net", "qa.short"]
            )

    def test_primary_hold(self):
        x = report(65536, regions=13)
        self.assertFalse(evaluate(10882, x, False)["passed"])
        with self.assertRaises(ValueError):
            evaluate(10882, x, False, report(131072), True)
        with self.assertRaises(ValueError):
            evaluate(10882, report(65536), True)

    def test_tampering(self):
        for f in (
            lambda x: x.update(split="other"),
            lambda x: x["domains"]["english"].update(net=3),
            lambda x: x["trials"][5].update(gap=262144),
            lambda x: x["trials"][0].update(id=1),
            lambda x: x["trials"].pop(),
            lambda x: x["domains"]["qa"]["short"].update(nll=float("nan")),
        ):
            x = report(524288)
            f(x)
            with self.assertRaises(ValueError):
                evaluate(11778, x, True)
