"""Synthetic admission matrices. No scheduler queries or ledger reads."""

from copy import deepcopy
from itertools import product
from unittest import TestCase

from qr7_capacity import split

START, END = 1798766160, 1798938960
ARMS = ("f1", "f2", "h1", "h2")
QR = tuple(f"qr7-{a}/001" for a in ARMS)
REG = tuple(f"iterative-v4-{a}-s42/{i:03d}" for a, i in zip(ARMS, (5, 6, 10, 11)))
ACTIVE = ("job_running", "job_creating", "job_pending", "job_queuing",
          "job_scheduling", "job_starting", "job_stopping", "job_restarting")
CLOSED = ("job_stopped", "job_succeeded", "job_failed", "job_abnormal")


def sample(primary=(), extra=()):
    states = {}
    for keys, statuses in ((QR, extra), (REG, primary)):
        for i, key in enumerate(keys):
            status = statuses[i] if i < len(statuses) else CLOSED[i]
            states[key] = dict(id=f"synthetic-{len(states)}", status=status,
                               hours=0 if status in ACTIVE else i + 0.25)
    used = 8 * sum(s["status"] in ACTIVE for s in states.values())
    return (dict(states=states, committed=used),
            {k: states[k]["id"] for k in QR})


class Split(TestCase):
    def valid(self, args, primary, extra, adding=0, now=START):
        old = deepcopy(args)
        result = split(*args, now=now, adding=adding)
        self.assertEqual(args, old)
        for key, expected in dict(primary=primary, qr7=extra, total=primary + extra,
                                  available=32 - primary, after=primary + extra + adding).items():
            self.assertIs(type(result[key]), int)
            self.assertEqual(result[key], expected)
        self.assertIs(result.get("allowed", True), True)

    def invalid(self, args, adding=0, now=START):
        with self.assertRaises(ValueError):
            split(*args, now=now, adding=adding)

    def test_default_does_not_add_a_worker(self):
        args = sample(ACTIVE[:4], ACTIVE[4:])
        self.assertEqual(split(*args, now=START), split(*args, now=START, adding=0))

    def test_all_eight_worker_occupancies(self):
        # Every subset of four regular and four pinned workers, including 64 cards.
        for bits in range(256):
            statuses = [ACTIVE[i] if bits & (1 << i) else CLOSED[i % 4] for i in range(8)]
            args = sample(statuses[:4], statuses[4:])
            primary, extra = 8 * (bits & 15).bit_count(), 8 * (bits >> 4).bit_count()
            with self.subTest(bits=bits):
                self.valid(args, primary, extra)
                if primary < 32:
                    self.valid(args, primary, extra, adding=8)
                else:
                    # Spare scoped cards cannot authorize a fifth regular worker.
                    self.invalid(args, adding=8)

    def test_scheduler_status_cross_product(self):
        for p, q in product(ACTIVE + CLOSED, repeat=2):
            with self.subTest(primary=p, extra=q):
                self.valid(sample([p], [q]), 8 * (p in ACTIVE), 8 * (q in ACTIVE), adding=8)

    def test_window_is_half_open(self):
        for status in ACTIVE:
            args = sample(["job_pending"], [status])
            for now in (START, END - 1):
                self.valid(args, 8, 8, now=now)
            for now in (START - 1, END, START * 1000):
                self.invalid(args, now=now)
        for now in (START - 1, END):
            self.valid(sample(ACTIVE[:3]), 24, 0, adding=8, now=now)
        for bad in (False, True, float(START), str(START), None):
            self.invalid(sample(), now=bad)

    def test_restarts_and_terminal_history(self):
        for a, number in product(ARMS, range(5, 12)):
            snap, pins = sample(extra=ACTIVE[:4])
            # Only one regular worker remains in this fixture.
            snap["states"] = {k: v for k, v in snap["states"].items() if k in QR}
            snap["states"]["receipt-pilot"] = dict(id="pilot", status="job_failed", hours=8)
            for i in range(4, number + 1):
                status = "job_stopped" if i < number else "job_restarting"
                snap["states"][f"iterative-v4-{a}-s42/{i:03d}"] = dict(
                    id=f"job-{i}", status=status, hours=12.5)
            snap.update(committed=40, available=0, research_committed=40,
                        other_group_commitments=0, research_running=8)
            self.valid((snap, pins), 8, 32, adding=8)
            # A second nonterminal attempt for this arm is ambiguous even at 48 cards.
            other = 11 if number == 5 else 5
            snap["states"][f"iterative-v4-{a}-s42/{other:03d}"] = dict(
                id="duplicate-arm", status="job_queuing", hours=0)
            snap.update(committed=48, research_committed=48)
            self.invalid((snap, pins))

    def test_exact_pinned_roster_even_after_completion(self):
        for status, key in product(("job_running", "job_succeeded"), QR):
            snap, pins = sample(extra=[status] * 4)
            self.invalid((snap, {k: v for k, v in pins.items() if k != key}))
            self.invalid((snap, dict(pins, **{"qr7-f1/002": "another"})))
            self.invalid((snap, {**pins, key: "different"}))
            peer = QR[(QR.index(key) + 1) % 4]
            self.invalid((snap, {**pins, key: pins[peer], peer: pins[key]}))
            missing = deepcopy(snap)
            del missing["states"][key]
            missing["committed"] -= 8 * (status in ACTIVE)
            self.invalid((missing, pins))
            for bad in ("", None, 3, pins[peer]):
                wrong = deepcopy(snap)
                wrong["states"][key]["id"] = bad
                self.invalid((wrong, {**pins, key: bad}))

    def test_matching_ids_cannot_enlarge_or_rename_the_exception(self):
        snap, pins = sample(extra=ACTIVE[:4])
        key = "qr7-f1/002"
        snap["states"][key] = snap["states"].pop(QR[0])
        pins[key] = pins.pop(QR[0])
        self.invalid((snap, pins))
        snap, pins = sample(extra=ACTIVE[:4])
        snap["states"][key] = dict(id="fifth", status="job_restarting", hours=3)
        pins[key] = "fifth"
        snap["committed"] = 40
        self.invalid((snap, pins))

    def test_only_registered_live_names(self):
        for key in ("receipt-pilot", "unlisted", "qr7-f1/002", "qr7-f1/01", "qr7-f3/001",
                    REG[0] + "-extra", REG[0] + "\n", REG[0].upper(),
                    *(f"iterative-v4-f1-s42/{k}" for k in ("004", "012", "5", "0005", "０１１")),
                    "iterative-v4-h1-s43/005", "iterative-v4-f3-s42/005", "iterative-v3-f2-s42/006"):
            snap, pins = sample(["job_pending"])
            snap["states"][key] = snap["states"].pop(REG[0])
            with self.subTest(key=key):
                self.invalid((snap, pins))

    def test_irreconcilable_raw_inventory_and_invalid_additions(self):
        snap, pins = sample(["job_running"], ["job_queuing"])
        for n in (0, 8, 12, 15, 17, 20, 24, 32, 72, -8, "16", 16., None):
            self.invalid((dict(snap, committed=n), pins))
        for key in (QR[0], REG[0]):
            wrong = deepcopy(snap)
            wrong["states"][key]["gpu_count"] = 4
            self.invalid((wrong, pins))
        self.invalid((dict(states=snap["states"]), pins))
        self.invalid((dict(committed=0), pins))
        self.invalid((dict(committed=0, states=[]), pins))
        empty, pins = sample()
        self.invalid((dict(empty, committed=False), pins))
        for adding in (-8, 1, 4, 16, 32, 0., 8., True, False, "8", None):
            self.invalid((empty, pins), adding=adding)

    def test_duplicate_ids_unknown_status_and_invalid_charges(self):
        for key in (QR[0], QR[1], REG[0], REG[1]):
            for field, bad_values in (
                ("id", ("", False, None, "synthetic-2", "synthetic-7")),
                ("status", ("running", "job_cancelled", "job_unknown", None, [], 1)),
                ("hours", (True, False, "8", -0.1, None, float("inf"), float("nan"))),
            ):
                for value in bad_values:
                    snap, pins = sample(["job_running"], ["job_pending"])
                    snap["states"][key][field] = value
                    with self.subTest(key=key, field=field, value=value):
                        self.invalid((snap, pins))
                snap, pins = sample()
                del snap["states"][key][field]
                self.invalid((snap, pins))
