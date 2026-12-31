from array import array
import unittest
from source_131 import LENGTH, EXCHANGE, SHORT
from source_131.inputs import classify, repeats
from source_131.roster import HERE
from donor_65.members import read


class TestInputs(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(
            [
                classify(n)
                for n in (
                    -1,
                    0,
                    EXCHANGE - 1,
                    EXCHANGE,
                    LENGTH - SHORT - 1,
                    LENGTH - SHORT,
                )
            ],
            ["absent", "exchanged", "exchanged", "buffer", "buffer", "local"],
        )

    def test_matches_exclude_the_predicted_sequence(self):
        ids = array("I", range(LENGTH))
        self.assertEqual(repeats(ids.tobytes()), [("absent", "absent")] * 8)
        t = LENGTH - 256
        ids[12:52] = ids[t - 8 : t + 32]
        self.assertEqual(repeats(ids.tobytes())[0], ("exchanged", "exchanged"))
        ids[-1000:-968] = ids[t : t + 32]
        self.assertEqual(repeats(ids.tobytes())[0], ("local", "exchanged"))
        with self.assertRaises(ValueError):
            repeats(ids.tobytes()[:-4])

    def test_locked_inputs(self):
        meta = read(
            HERE / "inputs.json",
            "30a8c01a90638f8b64ab94e5e520a23a3ee39e7cc69afc9b367389bf7c1e9a2d",
        )
        self.assertEqual(meta["min_distance"], 65537)
        self.assertEqual(meta["all"]["full"]["exchanged"], 0)
        self.assertEqual(meta["all"]["both_absent"], 537)
        self.assertEqual(meta["all"]["blocks"], 576)
        self.assertEqual(
            [meta["by_domain"][k]["parents"] for k in ("en", "zh", "math", "qa")],
            [6, 0, 66, 0],
        )
