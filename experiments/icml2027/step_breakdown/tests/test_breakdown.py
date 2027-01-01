"""Generated timing geometry only. No runtime, device or data dependencies."""

from copy import deepcopy
import json
from math import fsum
from unittest import TestCase

from step_breakdown import Visit, summarize, verify_rank


def visits(unit, reverse):
    result = []
    for i in range(32):
        j = 31 - i if reverse else i
        result.append([j] + [(10 * i + offset) * unit for offset in (1, 2, 3, 5, 7, 9)])
    return result


def example():
    items = []
    for count in range(9, 17):
        item = dict(count=count, workers=[], sections=[], breakdown=[], seconds=17.,
                    private="NEVER_EMIT")
        for rank in range(8):
            item["workers"].append(dict(rank=rank, seconds=float(rank + 10), host="NEVER_EMIT"))
            spans, facts = [], []
            for slot in range(2):
                linked = (rank - count + 1 - 4 * slot) % 8 in (0, 2)
                unit = .001 * (1 + slot) * (1 + linked)
                spans.extend([.01, .125, 320 * unit, 640 * unit])
                facts.append(dict(
                    linked=linked, forward=visits(unit, False), replay=visits(2 * unit, True),
                    ce=[32, 32, 31, 31, 1] if linked else [512, 512, 0, 0, 512],
                ))
            item["sections"].append([*spans, .01, .02])
            item["breakdown"].append(facts)
        items.append(item)
    return items


class Contract(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.updates = example()

    def test_complete_rotation_and_closure(self):
        result = summarize(self.updates)
        text = json.dumps(result, allow_nan=False)
        for omitted in ("NEVER_EMIT", "workers", "sections", "breakdown\"", "rank\":"):
            self.assertNotIn(omitted, text)
        self.assertEqual(result["work"], dict(
            plain_rows=96, linked_rows=32, physical_positions=8 * 16 * 131072,
            supervised_targets=8 * (12 * 131072 + 256), segments_each_direction=4096,
            child_events=49152, decoder_layer_calls_each_direction=114688,
            ce_calls_each_direction=50176, empty_calls_each_direction=992,
            active_table_derivatives=49184,
            logical_logits_each_direction=8 * (12 * 131072 + 256) * 248070,
        ))
        for view, n in (("all", 64), ("slowest", 8)):
            data = result[view]
            self.assertEqual(data["observations"], n)
            for slot, factor in (("no_sync", 1), ("sync", 2)):
                for role, multiplier in (("linked", 2), ("plain", 1)):
                    row = data["by_slot"][slot][role]
                    self.assertEqual(row["observations"], n // 4 * (1 if role == "linked" else 3))
                    times = row["mean_ms"]
                    s = factor * multiplier
                    self.assertAlmostEqual(times["forward_prepare"], 32 * s)
                    self.assertAlmostEqual(times["forward_decoder_alignment"], 64 * s)
                    self.assertAlmostEqual(times["forward_vocabulary_ce"], 64 * s)
                    self.assertAlmostEqual(times["forward_pointer_loss"], 64 * s)
                    self.assertAlmostEqual(times["forward_remainder"], 96 * s)
                    self.assertAlmostEqual(times["backward_remainder"], 192 * s)
                    self.assertAlmostEqual(fsum(times.values()), 135 + 960 * s)
            self.assertAlmostEqual(fsum(data["mean_ms"].values()) * n / 1000, data["event_seconds"])
        self.assertEqual(result["slowest"]["rank_seconds"], 8 * 17.)

    def test_role_changes_and_ties(self):
        updates = deepcopy(self.updates)
        for u in updates:
            for r in u["workers"]:
                r["seconds"] = 10.
            u["seconds"] = 10.
            u["sections"][0][0] = .125
        out = summarize(updates)
        self.assertAlmostEqual(out["slowest"]["mean_ms"]["inputs"], 135.)
        for item in updates:
            leader = next(i for i, rows in enumerate(item["breakdown"]) if rows[0]["linked"])
            item["workers"][leader]["seconds"] = item["seconds"] = 20.
        observed = summarize(updates)["slowest"]["by_slot"]
        self.assertEqual(observed["sync"]["linked"], dict(observations=0))
        self.assertEqual(observed["no_sync"]["linked"]["observations"], 8)

    def test_rounded_parent_endpoint(self):
        item = self.updates[0]
        row = deepcopy(item["breakdown"][0])
        sections = item["sections"][0]
        row[0]["forward"][-1][-1] = sections[2] + 1e-6
        self.assertTrue(verify_rank(9, 0, 10., sections, row))
        row[0]["forward"][-1][-1] += 1e-5
        with self.assertRaises(ValueError):
            verify_rank(9, 0, 10., sections, row)

    def test_incomplete_and_invalid_rank(self):
        item = self.updates[0]
        base = [9, 0, 10., item["sections"][0], item["breakdown"][0]]
        for path, value in (
            ((0,), 8), ((1,), False), ((2,), 0.01), ((3, 2), float("nan")),
            ((3, 7), 0.), ((4, 0, "ce", 4), True), ((4, 1, "linked"), True),
            ((4, 0, "replay", 3, 0), 31), ((4, 0, "forward", 0, 0), 1),
            ((4, 0, "forward", 0, 3), -1.), ((4, 1, "replay", 1, 1), 0.),
            ((4, 0, "forward", 0, 6), 0.), ((4, 1, "replay", 1, 5), float("inf")),
            ((4, 1, "replay", 5), [1, 2.]), ((4, 0, "forward"), []),
            ((4, 0, "extra"), []),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                args = deepcopy(base)
                dest = args
                for key in path[:-1]:
                    dest = dest[key]
                dest[path[-1]] = value
                verify_rank(*args)

    def test_incomplete_rotation_and_corrupt_last_observation(self):
        for updates in (self.updates[:-1], self.updates[::-1]):
            with self.assertRaises(ValueError):
                summarize(updates)
        for path, value in (
            (("workers", 7, "rank"), 6), (("seconds",), 18.),
            (("breakdown", 7, 1, "ce"), None), (("sections",), []),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                items = [*self.updates[:-1], deepcopy(self.updates[-1])]
                parent = items[-1]
                for k in path[:-1]:
                    parent = parent[k]
                parent[path[-1]] = value
                summarize(items)


class Recorder(TestCase):
    def test_checkpoint_stop_is_preserved_and_loss_is_closed(self):
        class StopRecomputationError(Exception):
            pass

        events = iter(range(12))
        record = Visit(lambda: next(events))
        exc = StopRecomputationError()
        for i in (1, 0):
            with record.prepare(i):
                pass
            with record.denoise():
                pass
            with self.assertRaises(StopRecomputationError) as caught, record.loss():
                raise exc
            self.assertIs(caught.exception, exc)
        self.assertEqual(record.finish(float), [[1, 0., 1., 2., 3., 4., 5.],
                                                [0, 6., 7., 8., 9., 10., 11.]])
        with self.assertRaises(ValueError):
            record.finish(float)

    def test_missing_loss_cannot_be_admitted(self):
        record = Visit(lambda: 1)
        with record.prepare(0):
            with self.assertRaises(ValueError), record.denoise():
                pass
        with record.denoise():
            pass
        with self.assertRaises(ValueError), record.prepare(1):
            pass
        with self.assertRaises(ValueError):
            record.finish(float)
