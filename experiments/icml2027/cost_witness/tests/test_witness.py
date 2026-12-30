"""Small generated timelines with no data, model, or scheduler dependency."""

from copy import deepcopy
from hashlib import sha256
import unittest

from cost_witness import digest, verify


def _hash(value):
    return sha256(str(value).encode()).hexdigest()


def _clock(step):
    return 10 + (step - 11649) * 0.1


def _work(step, span, full):
    return dict(
        span=span,
        retrieve=full,
        rows=256,
        trials=40 if full else 0,
        constructed=40 if full else 0,
        linked=32 if full else 0,
        sha256=_hash(f"development-{step}"),
    )


def packet(hit=11700, *, target=None, pauses=()):
    """Generate a clean run by advancing the trainer, with a known pre-check hit."""
    target = _clock(hit) - 0.01 if target is None else target
    out = dict(
        review_sha256=_hash("evidence"),
        target=target,
        alarm=4096,
        terminal=_hash(11778),
        pin=dict(step=hit, hours=_clock(hit), sha256=_hash(hit)),
        training=[],
        costs=[],
        checkpoints=[],
        development=[],
        repeat=_work("repeat", 131072, True),
    )
    pins = {128, 512, 4096}
    for first in (1, 8835, 10883, 11395):
        pins.update([first, first + 1, first + 119])
        if first != 1:
            pins.add(first - 1)
    crossings = {"1.0": 4096}
    attempt = 1
    for i in range(11649, 11779):
        width = 262144 if i <= 11650 else 524288
        h = _clock(i)
        grant = _hash(f"grant-{attempt}")

        def charge(name, delta, **extra):
            out["costs"].append(
                dict(step=i, hours=h + delta, event=name, attempt=f"{attempt:032x}", **extra)
            )

        if i == 11652:
            charge("replayed", -0.04)
        if i == hit:
            pins.add(i)
            crossings[str(target)] = i
        end = i in (11650, 11778)
        stop = end or i == 11770
        full = stop or i in pins
        dev = full or i % 128 == 0
        out["training"].append(dict(step=i, width=width, hours=h, dev=dev))
        if dev:
            out["development"].append(
                dict(step=i, hours=h, promotion=True if end else None, **_work(i, width, full))
            )
        charge("update", 0.005)
        restore = stop or i in (11651, 11652) or i in pauses
        if restore:
            pins.add(i)
        if restore or dev:
            out["checkpoints"].append(
                dict(
                    step=i,
                    grant_sha256=grant,
                    sha256=_hash(i),
                    hours=h,
                    pins=sorted(pins),
                    cost_steps=crossings.copy(),
                )
            )
            charge("checkpoint", 0.01)
        if restore:
            charge("restored", 0.02, checkpoint_sha256=_hash(i))
        if stop or i in pauses:
            charge("exit", 0.03, grant_sha256=grant)
            attempt += 1
            if i < 11778:
                charge("admitted", 0.04)
    return out


def _check(doc):
    return verify(doc, expected=digest(doc))


class Witness(unittest.TestCase):
    def test_every_possible_hit(self):
        for step in range(11651, 11779):
            # The final step needs evidence from the preceding charge.
            target = _clock(step - 1) + 0.003 if step == 11778 else None
            result = _check(packet(step, target=target))
            self.assertEqual(result["step"], step)
            self.assertEqual(result["hours"], _clock(step))
            self.assertFalse(result["pre_evaluation_sample_recovered"])

    def test_post_crosses_one_earlier(self):
        for step in (11651, 11652, 11653, 11700, 11770, 11771, 11777, 11778):
            data = packet(step, target=_clock(step - 1))
            self.assertEqual(_check(data)["first_post_step"], step - 1)

    def test_clean_pauses(self):
        pauses = [11649, 11651, 11652, 11699, 11700, 11701, 11776]
        data = packet(pauses=pauses)
        pristine = deepcopy(data)
        self.assertEqual(_check(data)["pauses"], len(pauses))
        self.assertEqual(pristine, data)
        for step in (11649, 11651, 11701):
            bad = deepcopy(data)
            bad["costs"].remove(
                next(e for e in bad["costs"] if e["event"] == "admitted" and e["step"] == step)
            )
            with self.assertRaises(ValueError):
                _check(bad)

    def test_ambiguous_terminal_and_infeasible_hits(self):
        # The full terminal check also happens if there is no hit at all.
        for data in (
            packet(11778),
            packet(11650),
            packet(target=_clock(11701)),
            packet(target=_clock(11698)),
            packet(target=_clock(11649)),
            packet(target=1.0),
            packet(target=401),
        ):
            with self.assertRaises(ValueError):
                _check(data)
        # Even when the post-check index alone permits both steps, the
        # previous update's charge proves the hit could not have waited.
        with self.assertRaises(ValueError):
            _check(packet(target=_clock(11698) + 0.003))

    def test_replay_and_restart_are_predecision_evidence(self):
        # Neither previous post-check price has reached the target. The
        # replay event or admission charge can still force an earlier hit.
        for data in (
            packet(11653, target=_clock(11652) - 0.05),
            packet(11772, target=_clock(11770) + 0.035),
        ):
            with self.assertRaises(ValueError):
                _check(data)

    def test_regular_score_cannot_hide_a_full_check(self):
        data = packet(11776)
        doc = next(d for d in data["development"] if d["step"] == 11776)
        doc.update(_work(11776, 524288, False))
        with self.assertRaisesRegex(ValueError, "earlier crossing"):
            _check(data)
        # Moving a claimed crossing to the last mandatory check while
        # retaining an off-grid full check also cannot pass.
        data = packet(11777)
        data["pin"] = dict(step=11778, hours=_clock(11778), sha256=_hash(11778))
        with self.assertRaisesRegex(ValueError, "registered crossing differs"):
            _check(data)

    def test_pin_cannot_replace_trigger_evidence(self):
        # Change all cost pins to a later, real, clean-pause payload.
        data = packet(pauses=[11700, 11701])
        data["pin"] = dict(step=11701, hours=_clock(11701), sha256=_hash(11701))
        for cp in data["checkpoints"]:
            cuts = cp["cost_steps"]
            if cp["step"] >= 11700:
                cuts.pop(str(data["target"]))
            if cp["step"] >= 11701:
                cuts[str(data["target"])] = 11701
        with self.assertRaisesRegex(ValueError, "registered crossing differs"):
            _check(data)
        # First 524K has a mandatory restore even without a cost trigger.
        data = packet(11651, target=_clock(11650))
        data["training"][2]["dev"] = False
        data["development"].pop(1)
        with self.assertRaisesRegex(ValueError, "earlier crossing"):
            _check(data)

    def test_artifact_and_schema_corruption(self):
        original = packet()
        for key, idx, edit in (
            ("training", 1, dict(hours=_clock(11649))),
            ("training", 0, dict(dev=0)),
            ("training", 2, dict(width=262144)),
            ("development", 0, dict(promotion=False)),
            ("development", 1, dict(retrieve=False)),
            ("development", -1, dict(retrieve=1)),
            ("development", 1, dict(linked=0)),
            ("development", 1, dict(sha256=_hash("development-11650"))),
            ("development", -2, dict(trials=40)),
            ("costs", 1, dict(hours=900)),
            ("costs", 0, dict(event="failed")),
            ("costs", 0, dict(attempt="0" * 32)),
            ("checkpoints", 0, dict(grant_sha256=_hash("wrong"))),
            ("checkpoints", 0, dict(pins=[1, True])),
            ("checkpoints", 0, dict(cost_steps={"1.0": 4097})),
            ("checkpoints", -1, dict(cost_steps={"1.0": 4096})),
            ("checkpoints", -1, dict(sha256=_hash("other"))),
        ):
            bad = deepcopy(original)
            bad[key][idx].update(edit)
            with self.subTest(key=key, edit=edit), self.assertRaises(ValueError):
                _check(bad)
        for key in ("costs", "training", "development", "checkpoints"):
            bad = deepcopy(original)
            bad[key].pop(1)
            with self.assertRaises(ValueError):
                _check(bad)

    def test_missing_or_unapproved_projection(self):
        good = packet()
        changed = deepcopy(good)
        changed["review_sha256"] = _hash("different")
        with self.assertRaisesRegex(ValueError, "unapproved"):
            verify(changed, expected=digest(good))
        for update in (
            dict(review_sha256=None),
            dict(alarm=11649),
            dict(repeat=dict(good["repeat"], span=262144)),
            dict(repeat=dict(good["repeat"], retrieve=False)),
            dict(terminal=_hash("missing")),
            dict(pin=dict(good["pin"], hours=True)),
            dict(pin=dict(good["pin"], sha256=_hash("wrong"))),
            dict(target=True),
            dict(target=float("nan")),
            dict(unexpected=True),
        ):
            with self.assertRaises(ValueError):
                _check(dict(good, **update))
