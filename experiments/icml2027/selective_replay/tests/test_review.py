"""Independently exercise all public receipts and refusal on altered evidence."""

from copy import deepcopy
import unittest

from selective_replay import review as r


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = r.load()

    def test_release(self):
        result = r.report(self.source)
        self.assertEqual(r.encode(result), (r.HERE / "frontier.json").read_bytes())
        self.assertEqual(sum(len(x) for x in result["exact"].values()), 32)
        self.assertEqual(result["metadata"]["diffusion"]["frontier"], ["head", "body", "both"])
        self.assertEqual(
            result["metadata"]["ar"]["frontier"], ["ce2", "layer1", "local", "head", "body", "both"]
        )

    def test_mutations(self):
        for path, key, value in (
            (("source",), "hardware_qualified", True),
            (("source", "backend"), "files", 1),
            (("metadata", "ar", "cast"), "synthetic", False),
            (("metadata", "diffusion", "both"), "trainable_parameters", 1013403681),
            (("metadata", "ar", "head"), "forward_projection_tiles", [4096]),
            (("metadata", "ar", "layer1"), "replay_casts", 1),
            (("metadata", "diffusion", "ce2"), "planned_retained_chunks", 1),
            (("metadata", "diffusion", "local"), "initial_bytes", 1),
            (("metadata", "diffusion", "body"), "backward_matrix_flops", 2),
            (("metadata", "ar", "both"), "outer_checkpoint", True),
            (("numerical", 1), "group", 2.0),
            (("numerical", 3), "reference_pages", "2" * 64),
            (("numerical", 2, "cells", "local", "leases"), "casts", True),
            (("numerical", 0, "cells", "body", "work", "backward"), "matrix_flops", 2),
        ):
            with self.subTest(path=path, key=key):
                sample = deepcopy(self.source)
                obj = sample
                for name in path:
                    obj = obj[name]
                self.assertNotEqual((type(value), value), (type(obj[key]), obj[key]))
                obj[key] = value
                with self.assertRaises(ValueError):
                    r.verify(sample)

    def test_additive_savings(self):
        for decoder in r.DECODERS:
            for tiny in (True, False):

                def delta(schedule):
                    return r.predicted(decoder, schedule, tiny)["total"]

                self.assertEqual(delta("both"), delta("head") + delta("body"))
                self.assertEqual(delta("local"), delta("layer1") + delta("ce2"))
                self.assertEqual(delta("cast"), delta("native"))
                self.assertGreater(delta("body"), delta("layer1"))
