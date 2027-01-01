"""Generated aggregates only. No family payloads or model dependencies."""

from copy import deepcopy
from unittest import TestCase, mock

from gate_margins.table import TICKET
from gate_margins.tests.test_table import dummy
from sums_262 import table as t


def fixture():
    def single(arm, i):
        identity = dict(arm=arm, cycle=4, step=11650, positions=8926258176, seed=42,
                        checkpoint=str(i) * 64, source=t.snapshots.SOURCE, release=t.snapshots.RELEASE)
        results = {}
        for lang, n in zip(t.DOMAINS, (1, 1, 2), strict=True):
            rows = results[lang] = {}
            for mode in t.MODES:
                count = (16 + 4 * i) * n
                routes = 0 if mode in ("sparse_off", "memory_off") else n
                rows[mode] = dict(
                    prompts=80*n, families=20*n, exact=count, first=count, joint=(i-1)*n,
                    choice=count + n / 3, joint_choice=0, first_nll=4-i,
                    x_margin=i/8, y_margin=-i/4, both_pages=65*routes,
                    target_on_selected_page=6*routes, alternative_on_selected_page=4*routes,
                )
        null = {k: dict(gain=0., interval=[0., 0.]) for k in t.OUTCOMES}
        return dict(version="distant-sums-dev-v1", panel=t.PANEL, span=262144,
                    identity=identity, receipt=str(i+2)*64, implementation="a"*64,
                    results=results, paired_interventions={m: deepcopy(null) for m in t.MODES[1:]})

    a, b = single("F1", 1), single("F2", 2)
    values = dict(exact=.05, choice=.05, first_nll=1, x_margin=.125, y_margin=-.25)
    pair = dict(deepcopy(b), baseline=a["identity"].copy(), baseline_receipt=a["receipt"],
                paired_models={k: dict(gain=v, interval=[v, v]) for k, v in values.items()})
    return a, b, pair, a["identity"].copy(), b["identity"].copy()


class Tables(TestCase):
    def test_render(self):
        docs = fixture()
        t.audit(*docs)
        text = "\n".join(t.render(*docs[:3]))
        for fragment in ("0/40", "2/40", "F2 vs F1", "x margin", "y margin", "2027",
                         "English".lower(), "chinese", "6 / 4", "cannot select"):
            self.assertIn(fragment, text)

    def test_binding_and_signs(self):
        for edit in (
            lambda a, b, p: p.update(baseline_receipt=p["receipt"]),
            lambda a, b, p: p["baseline"].update(step=11514),
            lambda a, b, p: p["results"]["all"]["live"].update(joint=0),
            lambda a, b, p: p["paired_models"]["first_nll"].update(gain=-1),
            lambda a, b, p: p["paired_models"]["choice"].update(interval=[.2, .1]),
            lambda a, b, p: p["paired_models"]["exact"].update(interval=[0, .012345]),
            lambda a, b, p: a["paired_interventions"]["feedback_off"]["y_margin"].update(interval=[0, 1]),
            lambda a, b, p: a["identity"].update(checkpoint="f"*64),
            lambda a, b, p: a.update(span=131072),
            lambda a, b, p: a.update(eligible_for_selection=True),
        ):
            docs = fixture()
            edit(*docs[:3])
            with self.assertRaises(ValueError):
                t.audit(*docs)

    def test_impossible_counts_or_unmatched_controls(self):
        for mode, bad in (
            ("live", dict(joint=6)), ("live", dict(joint_choice=10)), ("live", dict(exact=True)),
            ("live", dict(choice=20.01)), ("live", dict(first_nll=float("inf"))),
            ("live", dict(target_on_selected_page=16)), ("sparse_off", dict(both_pages=1)),
            ("linear_off", dict(first=19)), ("copy_off", dict(both_pages=60)),
            ("memory_off", dict(y_margin=.3)), ("feedback_off", dict(x_margin=.1)),
        ):
            docs = fixture()
            docs[0]["results"]["english"][mode].update(bad)
            with self.assertRaises(ValueError, msg=str(bad)):
                t.audit(*docs)

    def test_required_primary_and_extra(self):
        # Isolate the margin link from the existing snapshot verifier.
        side = dict(development="a"*64, extra="b"*64, profile="c"*64, replay="d"*64)
        b = dict(arm="F1", step=11650, width=262144, reported_gate=True, sidecars=side)
        reports = {str(k): "e"*64 for k in (8834, 10882, 11394)}
        prior = dict(reports=reports, chain="f"*64, primary=dummy(131072), passed=True)
        card = dict(arm="F1", step=11650, passed=True, previous=prior["chain"], chain="1"*64,
                    registration=TICKET, seed=42, split="development", primary=dummy(262144),
                    extra=dummy(131072), reports={**reports, "11650": side["development"],
                                                 "extra": side["extra"]})

        def verify():
            with mock.patch.object(t, "read", side_effect=[b, b, prior, prior, card]), \
                 mock.patch.object(t, "verify"):
                t.boundary("F1", "2"*64)

        verify()
        card["extra"]["domains"]["english"]["room"] = -1
        with self.assertRaises(ValueError):
            verify()
        b["reported_gate"] = False
        card["extra"] = dummy(131072)
        with self.assertRaises(ValueError):
            verify()
