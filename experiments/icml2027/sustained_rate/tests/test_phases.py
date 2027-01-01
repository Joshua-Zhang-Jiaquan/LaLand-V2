"""Generated timing records only."""

from copy import deepcopy
import json
import unittest

from sustained_rate.phases import summarize


def generated():
    rows = []
    for count in range(1, 121):
        workers = []
        sections = [] if 9 <= count <= 16 else None
        for rank in range(8):
            distance = (rank - (count - 9)) % 8
            workers.append(dict(rank=rank, seconds=8. if distance == 0 else 6., extra=True))
            if sections is not None:
                sections.append([
                    float(distance == 0), .125, .25, .5,
                    2. * (distance == 4), .25, .5, 1., rank / 16, 0.,
                ])
        rows.append(dict(count=count, workers=workers, sections=sections, other="ok"))
    return rows


class Phases(unittest.TestCase):
    def test_totals_and_serial_rows(self):
        updates = generated()
        before = deepcopy(updates)
        result = summarize(updates)
        self.assertEqual(updates, before)
        encoded = json.dumps(result, allow_nan=False)
        for k in ("step", "inputs", "weights", "workers", "extra"):
            self.assertNotIn(f'"{k}"', encoded)
        self.assertEqual([result[k] for k in ("first", "last", "updates", "ranks")], [9, 16, 8, 8])
        group = result["all"]
        self.assertEqual(group["observations"], 64)
        wall = 8 * (8 + 7 * 6)
        total = 64 * (2.625 + 3 / 8 + 3.5 / 16)
        self.assertEqual(group["rank_seconds"], wall)
        self.assertEqual(group["event_seconds"], total)
        self.assertEqual(group["coverage"], total / wall)
        self.assertEqual(group["margin_seconds"], wall - total)
        phases = group["phases"]
        self.assertEqual(phases["backward"], dict(
            mean_ms=1500., share=96 / total, rank_share=96 / wall,
        ))
        self.assertEqual(phases["optimizer"]["mean_ms"], 0.)
        self.assertAlmostEqual(sum(p["share"] for p in phases.values()), 1.)
        self.assertAlmostEqual(sum(p["rank_share"] for p in phases.values()), total / wall)
        for name, expected in (("no_sync", 500.), ("sync", 1000.)):
            row = group["rows"][name]
            self.assertEqual([row[k]["observations"] for k in ("all", "linked", "ordinary")],
                             [64, 16, 48])
            self.assertEqual(row["linked"]["input_setup"]["mean_ms"], expected)
            self.assertEqual(row["ordinary"]["input_setup"]["mean_ms"], 0.)
            self.assertEqual(row["all"]["total"]["mean_ms"], expected * 2)
            self.assertAlmostEqual(row["linked"]["input_setup"]["share"],
                                   expected / (2625 + 1000 * 3.5 / 16 + expected))

    def test_slowest_and_ties(self):
        updates = generated()
        slow = summarize(updates)["slowest"]
        self.assertEqual(slow["observations"], 8)
        self.assertEqual(slow["rank_seconds"], 64)
        self.assertEqual(slow["rows"]["no_sync"]["ordinary"], dict(observations=0))
        self.assertEqual(slow["rows"]["sync"]["linked"], dict(observations=0))
        self.assertEqual(slow["phases"]["input_setup"]["mean_ms"], 1000.)
        for u in updates:
            for worker in u["workers"]:
                worker["seconds"] = 6.
        tied = summarize(updates)["slowest"]
        self.assertEqual(tied["phases"]["clip"]["mean_ms"], 0.)
        self.assertEqual(tied["rows"]["sync"]["linked"]["observations"], 2)

    def test_recompute_slowest_after_reduction(self):
        updates = generated()
        for u in updates[8:16]:
            u["sections"] = [[0., .125, .25, .5] * 2 + [0., 0.] for _ in range(8)]
            for i, row in enumerate(u["workers"]):
                if row["seconds"] == 8:
                    u["sections"][i][1] = 5.875
        result = summarize(updates)["sensitivity"]
        self.assertEqual(result["seconds"], 64.)
        self.assertEqual(result["adjusted_ranks"], 0)
        targets = result["scenarios"]["targets"]
        # The originally slower worker now finishes first. The new maximum
        # belongs to one of the seven workers with a 0.25 s teacher interval.
        self.assertEqual(targets["half"]["seconds"], 8*5.875)
        self.assertEqual(targets["zero"]["seconds"], 8*5.75)
        self.assertEqual(targets["zero"]["slowest_rank_changes"], 8)
        self.assertEqual(targets["zero"]["saved_fraction"], .28125)
        self.assertEqual(result["scenarios"]["input_setup"]["zero"]["saved_fraction"], 0.)
        for q in result["scenarios"].values():
            self.assertLessEqual(q["zero"]["seconds"], q["half"]["seconds"])
            self.assertLessEqual(q["half"]["seconds"], 64.)

    def test_signed_margin_and_tolerance(self):
        for length, accepted, rejected in ((.0625, .366, .364), (.5, 2.98, 2.96)):
            updates = generated()
            for u in updates[8:16]:
                u["sections"] = [[0., length, length, length] * 2 + [0., 0.] for _ in range(8)]
                for worker in u["workers"]:
                    worker["seconds"] = accepted
            group = summarize(updates)["all"]
            self.assertLess(group["margin_seconds"], 0.)
            self.assertGreater(group["coverage"], 1.)
            adjusted = summarize(updates)["sensitivity"]
            self.assertEqual(adjusted["adjusted_ranks"], 64)
            whole = adjusted["scenarios"]["teacher_and_student"]
            self.assertAlmostEqual(whole["zero"]["seconds"], 0.)
            self.assertAlmostEqual(whole["half"]["saved_fraction"], .5)
            updates[15]["workers"][7]["seconds"] = rejected
            with self.assertRaises(ValueError):
                summarize(updates)

    def test_invalid(self):
        for path, bad in [
            ((0, "count"), True), ((30, "count"), 30), ((119, "workers"), []),
            ((20, "workers", 1, "rank"), True), ((17, "workers", 2, "rank"), 3),
            ((119, "workers", 7, "seconds"), 0.), ((0, "workers", 0, "seconds"), 4),
            ((7, "sections"), []), ((16, "sections"), []), ((20, "sections"), []),
            ((8, "sections"), None), ((15, "sections"), []), ((10, "sections", 1), []),
            ((13, "sections", 0, 8), False), ((13, "sections", 0, 9), -0.1),
            ((9, "sections", 1, 7), float("nan")), ((8, "workers", 1, "seconds"), float("inf")),
            *(((8, "sections", 2, i), 0.) for i in (1, 2, 3, 5, 6, 7)),
        ]:
            updates = generated()
            target = updates
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = bad
            with self.subTest(path=path), self.assertRaises(ValueError):
                summarize(updates)
        for case in (generated()[:-1], generated()):
            del case[17]["sections"]
            with self.assertRaises(ValueError):
                summarize(case)
