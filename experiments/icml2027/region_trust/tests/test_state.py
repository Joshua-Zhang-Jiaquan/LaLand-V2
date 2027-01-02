"""Generated vote ledgers and direct enumeration of binary group assignments."""

from dataclasses import FrozenInstanceError, replace
from itertools import product
from math import exp, fsum, isfinite, log, prod
import unittest

from calibrated_cache import Distribution, State as Calibrated
from remote_abstain.shares import Forecast as Bundle, Vote, predict
from region_trust.state import State
from vote_state.filter import State as Previous


def ledger(*entries, opening=12288):
    votes = tuple(Vote(1, p, w, w, mass, p < opening) for p, w, mass in entries)

    def endpoint(keep):
        parts = {}
        for v in votes:
            if keep or not v.remote:
                parts.setdefault(v.word, []).append(v.mass)
        atoms = tuple((w, fsum(a)) for w, a in sorted(parts.items()))
        return Distribution(1. - fsum(m for _, m in atoms), atoms)

    k, a = endpoint(True), endpoint(False)
    return Bundle(k, a, k, votes, 1. - k.base, 0., 0.)


class Trust(unittest.TestCase):
    def test_pool_matches_original_filter_every_step(self):
        opening = tuple(i % 13 for i in range(12288))
        new, old, reader = State.create(12288, "pool"), Previous(), Calibrated()
        for i in range(256):
            row, groups = (), ((), (), ())
            if i % 4 == 0:
                row = ((13007, 5, 6), (9900, opening[9900], 6), (17, opening[17], 4))
            elif i % 4 == 1:
                groups = (((13009, 2), (4100, opening[4100]), (13, opening[13])),
                          ((4100, opening[4100]),), ((13, opening[13]),))
            elif i % 4 == 2:
                groups = (((12345, 3),), (), ())
            original = reader.predict(row, groups, 16128+i)
            bundle = predict(original, opening, row, groups, 16128+i)
            eligible = any(v.remote for v in bundle.votes)
            prior = old.predict(bundle.intact, bundle.abstain, original.gate, eligible)
            f = new.predict(bundle)
            self.assertEqual(f.law, prior.laws["pooled"])
            self.assertEqual(f.active, (0,) if eligible else ())
            self.assertEqual(f.rates, (prior.rates["pooled"],) if eligible else ())
            word, nll = i % 13, 2. + i % 10
            scores, old = prior.observe(word, nll)
            value, new = f.observe(word, nll)
            _, reader = original.observe(word, nll)
            self.assertEqual(value, scores["pooled"])
            self.assertEqual(new.odds[0], old.pooled[0] - old.pooled[1])
        self.assertEqual(new.step, 256)
        self.assertRaises(ValueError, new.predict, bundle)

    def test_joint_assignments_repeated_word_and_simultaneous_updates(self):
        bundle = ledger((9100, 3, .13), (4200, 3, .12), (4, 5, .12), (6, 3, .11),
                        (5, 3, .04), (13000, 3, .1), (13007, 7, .04))
        s = State(12288, "region", 10, (-1., .4, 2.))
        f = s.predict(bundle)
        self.assertEqual(f.active, (0, 1, 2))
        self.assertEqual(dict(f.law.atoms)[7], .04)
        self.assertAlmostEqual(f.law.base + sum(dict(f.law.atoms).values()), 1.)
        for y in (3, 5, 7, 17):
            p = .2
            likelihoods = []
            joint = []
            for bits in product((0, 1), repeat=3):
                probability = prod(r if b else 1.-r for r, b in zip(f.rates, bits, strict=True))
                active = [v for v in bundle.votes if not v.remote or bits[v.position // 4096]]
                chance = p*(1.-sum(v.mass for v in active))
                chance += sum(v.mass for v in active if v.word == y)
                joint.append((bits, chance * probability))
                likelihoods.append(probability * chance)
            loss, child = f.observe(y, -log(p))
            self.assertEqual(loss, f.law.loss(y, -log(p)))
            self.assertAlmostEqual(loss, -log(fsum(likelihoods)), places=14)
            for i in range(3):
                on = fsum(v for bits, v in joint if bits[i])
                off = fsum(v for bits, v in joint if not bits[i])
                self.assertAlmostEqual(child.odds[i], log(on/off), places=13)
        reversed_votes = s.predict(bundle._replace(votes=bundle.votes[::-1]))
        self.assertEqual(f.law, reversed_votes.law)
        self.assertEqual(f.observe(3, 9.), reversed_votes.observe(3, 9.))
        self.assertEqual(s.odds, (-1., .4, 2.))
        self.assertRaises(FrozenInstanceError, setattr, f, "rates", ())
        self.assertRaises(FrozenInstanceError, setattr, s, "step", 11)
        self.assertRaises(TypeError, s.predict, bundle, word=3)

    def test_group_assignment_depends_on_absolute_posting_position(self):
        for opening, stripes in ((12288, (1,)), (258048, (4, 7))):
            b = ledger((4, 7, .13), (7, 9, .12), (4099, 9, .13), opening=opening)
            for mode, expected in (("region", (0, 1)), ("stripe", stripes), ("pool", (0,))):
                state = State.create(opening, mode)
                f = state.predict(b)
                self.assertEqual(f.active, expected)
                self.assertEqual(f.rates, (.5,) * len(expected))
                # The hypothetical rotation field is not an input to this filter.
                changed = b._replace(votes=tuple(v._replace(replacement=11) for v in b.votes))
                self.assertEqual(f, state.predict(changed))
                self.assertEqual(state.step, 0)

    def test_zero_mass_positions_stripes_and_clocks(self):
        for opening in (12288, 258048):
            width = opening // 4096
            b = ledger((4096, 3, .125), (opening-1, 1, 0.), (opening, 7, .25), opening=opening)
            for mode in ("stripe", "region"):
                s = State.create(opening, mode)
                self.assertEqual(s.odds, (0.,)*width)
                f = s.predict(b)
                first = 4096 % width if mode == "stripe" else 1
                self.assertEqual(f.active, (first, width-1))
                self.assertEqual(f.rates, (.5, .5))
                _, child = f.observe(3, 12.)
                self.assertGreater(child.odds[first], 0.)
                self.assertTrue(all(x == 0. for j, x in enumerate(child.odds) if j != first))
                for local in (ledger(opening=opening), ledger((opening, 2, .8), opening=opening)):
                    out = child.predict(local)
                    self.assertEqual(out.active, ())
                    self.assertEqual(out.law, local.intact)
                    self.assertEqual(out.observe(1, 4.)[1], replace(child, step=2))

    def test_underflow_cancellation_and_recovery_from_rounded_rate(self):
        s = State.create(12288, "region")
        b = ledger((49, 5, .5), (4201, 7, .25))
        f = s.predict(b)
        _, miss = f.observe(15, 1.e30)
        self.assertAlmostEqual(miss.odds[0], log(.375/.875))
        self.assertAlmostEqual(miss.odds[1], log(.5/.75))
        loss, hit = f.observe(5, 2000.)
        self.assertAlmostEqual(loss, log(4.))
        self.assertAlmostEqual(hit.odds[0], 2000. + log(.5/.875))
        self.assertTrue(all(map(isfinite, hit.odds)))
        # Stored log odds survive rounding. At this extreme the representable
        # distribution differs from an ideal real-valued sigmoid times .5.
        s = State(12288, "region", 1, (-1000., 1000., 0.))
        f = s.predict(b)
        self.assertEqual(f.rates, (0., 1.))
        loss, child = f.observe(5, 2000.)
        self.assertEqual(loss, f.law.loss(5, 2000.))
        self.assertGreater(loss, 2000.)
        self.assertGreater(loss - (1000. + log(2.)), 990.)
        self.assertGreater(child.odds[0], 990.)
        self.assertAlmostEqual(child.odds[1], 1000. + log(.75))
        # Excluding a dominant group must not subtract away another's tiny support.
        f = State(12288, "region", 3, (0., -500., 0.)).predict(ledger((6, 4, .5), (4200, 4, .25)))
        self.assertAlmostEqual(f.observe(4, 2000.)[1].odds[0], 500. + log(2.))

    def test_invalid_and_visibility(self):
        for val in ((0, "pool"), (12288., "pool"), (12288, "other")):
            self.assertRaises(ValueError, State.create, *val)
        s = State.create(12288, "region")
        for fields in (dict(odds=[0.]*3), dict(odds=(0.,)*2), dict(odds=(.1, 0., 0.)),
                       dict(step=-1), dict(step=True), dict(step=257),
                       dict(step=1, odds=(float("inf"),)*3)):
            self.assertRaises(ValueError, replace, s, **fields)
        b = ledger((10, 2, .125))
        for bad in (dict(position=-1), dict(position=True), dict(remote=False),
                    dict(position=16128, remote=False), dict(mass=-.1), dict(mass=float("nan")),
                    dict(mass=.13), dict(word=300000)):
            invalid = b._replace(votes=(b.votes[0]._replace(**bad),))
            self.assertRaises(ValueError, s.predict, invalid)
        for n, width in ((12288, 16128), (258048, 524032)):
            s = State.create(n, "region")
            b = ledger((width, 2, .5), opening=n)
            self.assertRaises(ValueError, s.predict, b)
            _, next_state = s.predict(ledger(opening=n)).observe(1, 5.)
            self.assertEqual(next_state.predict(b).active, ())
