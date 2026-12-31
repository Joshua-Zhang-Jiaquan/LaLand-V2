"""Check the CPU evidence without importing a model or starting workers."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from outer_clip import PATHS, WIDTHS, source_digest, verify


def example():
    return [
        dict(step=i, post=dict(step=i, model=i, gradients=f"clip{i}", moments=i),
             first_local=["rank0", "rank1"], pre_clip=f"raw{i}", sum=i,
             norm=2.0, coefficient=1 / (2.0 + 1e-6), clipped_norm=0.9999995)
        for i in (1, 2, 3)
    ]


class IndependentChecks(unittest.TestCase):
    def test_clip_required(self):
        verify(example())
        for field, value in (("norm", 1.0), ("norm", float("nan")), ("coefficient", 0.4),
                             ("coefficient", 1.0), ("clipped_norm", 0.9)):
            rows = example()
            rows[1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(rows)

    def test_unmatched_accumulation(self):
        for field, value in (("first_local", ["same"] * 2), ("pre_clip", "clip2"), ("sum", 1)):
            rows = example()
            rows[1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(rows)

    def test_missing_or_repeated_state(self):
        rows = example()
        with self.assertRaises(ValueError):
            verify(rows[:2])
        for key in ("step", "model", "gradients", "moments"):
            changed = deepcopy(rows)
            changed[2]["post"][key] = changed[0]["post"][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(changed)

    def test_record(self):
        path = Path(__file__).resolve().parents[1] / "evidence.json"
        result = json.loads(path.read_text())
        self.assertEqual(result["source_sha256"], source_digest())
        self.assertEqual(result["widths"], list(WIDTHS))
        self.assertEqual((result["ranks"], result["reader"], result["backend"]), (2, "F2", "gloo"))
        verify(result["updates"])
        paths = result["paths"]
        self.assertEqual(set(paths), {f"{mode}_{variant}" for mode, variant in PATHS})
        self.assertEqual(len({path["three_updates"] for path in paths.values()}), 1)
        for name, path in paths.items():
            self.assertEqual(path["replayed_steps"], [2, 3])
            counts = path["counts"]
            self.assertEqual(counts["ce_casts"], 12)
            self.assertEqual(counts["forward_entries"], 52)
            if name.endswith("bypass"):
                self.assertEqual(counts["groups"], 28)
                self.assertEqual(counts["replayed_groups"], 0)
                self.assertEqual(counts["backward_entries"], 52)
            else:
                self.assertGreater(counts["backward_entries"], 52)
