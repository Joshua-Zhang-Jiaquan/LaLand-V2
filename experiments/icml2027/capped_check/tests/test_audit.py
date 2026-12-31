import base64
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from capped_check import evidence as ev
from capped_check.numbers import compare, contrasts, decide, recompute, sign_test, summary


def fixture():
    # Both target documents belong to one observation, even when their
    # individual signs differ. Only the deployed cue condition improves.
    x = np.full((20, 2, 2, 2, 3, 2, 256), 4, dtype=np.float32)
    x[:, :, 0, 1, 1, 0] = 2
    x[:, :, 0, 1, 2, 0] = 2.5
    x[:, :, 1, 1, 0, 0] = 3.75
    x[:, :, 1, 1, 1, 0] = 3
    x[:, :, 1, 1, 2, 0] = 2.375
    mid = np.full((20, 2, 2, 256), 2.75)
    short = np.ones((20, 2, 256))
    return x, mid, short


class TestEstimates(unittest.TestCase):
    def test_direction_and_decisions(self):
        result = recompute(*fixture())
        self.assertEqual(sum(map(len, result["scores"].values())), 68)
        self.assertEqual(result["sign"]["extreme"], 2)
        self.assertEqual(result["sign"]["two_sided"], 2 / 2**20)
        self.assertTrue(all(result["decision"].values()))
        cue = result["scores"]["cue_live"]
        for metric, expected in dict(
            capped_gain=2, capped_swap=1, donated_gain=.75, gain_change=-1.25,
            remote_contribution=.5, remote_by_history=1.125, recent_gain=1.5,
            donated_remote_contribution=-.625, capped_over4=-1, capped_over16=.75,
        ).items():
            self.assertEqual(cue[metric]["mean"], expected)
            self.assertEqual(cue[metric]["positive" if expected > 0 else "negative"], 20)
        self.assertEqual(result["scores"]["cue_off"]["capped_gain"]["tied"], 20)
        for metric in ("capped_gain", "capped_over16", "capped_swap", "remote_contribution"):
            altered = deepcopy(cue)
            altered[metric]["ci95"][0] = 0.0
            decision = decide(altered)
            self.assertEqual(decision["long"], metric == "remote_contribution")
            self.assertEqual(decision["primary"], metric != "capped_gain")
            self.assertEqual(decision["older_contribution"], metric != "remote_contribution")

    def test_two_target_documents_and_language_strata(self):
        x, mid, short = fixture()
        x[:, 0, 0, 1, 1, 0] = 1
        x[:, 1, 0, 1, 1, 0] = 7
        x[:10, :, 0, 1, 1, 0] -= 1
        gain = contrasts(x, mid, short)["cue_live"]["capped_gain"]
        scores = summary(gain, np.random.default_rng(42).integers(10, size=(2, 10000, 10)))
        self.assertEqual(scores["by_domain"], dict(english=1, chinese=0))
        self.assertEqual(scores["ci95"], [.5, .5])
        self.assertEqual((scores["positive"], scores["tied"]), (10, 10))
        self.assertEqual(sign_test(gain)["extreme"], 2 * 2**10)

    def test_random_target_parity_with_registered_scorer(self):
        # This test alone imports the original statistics implementation.
        from capped_memory.stats import aggregate

        rng = np.random.default_rng(101)
        x, mid, crop = [rng.random(a.shape).astype("f4").astype("f8") for a in fixture()]
        expected = aggregate(x.reshape(40, 2, 2, 3, 2, 256), mid.reshape(40, 2, 256),
                             crop.reshape(40, 256))
        independent = recompute(x, mid, crop)
        compare(independent, expected)
        expected["scores"]["native_off"]["recent_swap"]["ci95"][1] += 1e-5
        with self.assertRaises(ValueError):
            compare(independent, expected)
        x[0, 0, 0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            recompute(x, mid, crop)


def payload(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def selection(x, middle, short):
    donor = np.zeros((20, 2, 13, 256), dtype="<f4")
    donor[:, :, 0] = short
    prior = np.ones((20, 2, 2, 8, 256), dtype="<f8")
    for world, col in enumerate((3, 8)):
        donor[:, :, col:col + 2] = x[:, :, world, 0, 0]
        donor[:, :, col + 2:col + 4] = x[:, :, world, 1, 0]
        prior[:, :, world, 2:4] = x[:, :, world, 1, 0]
        prior[:, :, world, 5] = x[:, :, world, 0, 0, 0]
        prior[:, :, world, 7] = short
    mid = np.zeros((20, 2, 6, 256), dtype="<f8")
    mid[:, :, [5, 2]] = middle
    return donor, mid, prior


class TestEvidence(unittest.TestCase):
    def test_control_mismatch(self):
        x, middle, short = fixture()
        d, _, w = selection(x, middle, short)
        args = (x.reshape(40, 2, 2, 3, 2, 256), d.reshape(40, 13, 256), w.reshape(40, 2, 8, 256))
        ev.match(*args, np.full((40, 2), 8))
        with self.assertRaisesRegex(ValueError, "routing"):
            ev.match(*args, np.zeros((40, 2)))
        d[0, 1, 9, 127] += .125
        with self.assertRaisesRegex(ValueError, "controls"):
            ev.match(*args, np.full((40, 2), 8))

    def test_complete_synthetic_report(self):
        x, medium, short = fixture()
        donor, crop, long = selection(x, medium, short)
        controls = ev.controls()
        for source, count in zip(controls[1:], (40, 80), strict=True):
            source["binding"]["ordered_routes"] = ev.digest(list(range(count)))
        header = ev.binding(controls)
        frames = []
        for i in range(20):
            check = dict(calls=1)
            if i in (0, 10):
                check.update(mutated=True, reference=dict(
                    peak=1e-7, count_error=1e-6, normalized=dict(mass=1e-8, values=1e-7),
                ))
            checks = [dict(route=4*i+j, checked=[[check]*3]*2) for j in range(4)]
            frames.append(dict(index=i, checks=checks, data=payload(x[i])))

        def write(folder, info, records):
            folder.mkdir()
            lines = []
            for name, record in zip(ev.FILES, [info, *records], strict=True):
                raw = json.dumps(record).encode()
                (folder / name).write_bytes(raw)
                lines.append(sha256(raw).hexdigest() + "  " + name + "\n")
            return sha256("".join(lines).encode()).hexdigest()

        with TemporaryDirectory() as folder, patch.object(ev, "controls", return_value=controls):
            root = Path(folder)
            parents = []
            for parent, data, size in zip(controls, (donor, crop, long), (0, 2, 4), strict=True):
                records = [
                    dict(ordinal=q, payload=payload(value), audits=[
                        dict(routing=q*size+j, changed=8) for j in range(size)
                    ]) for q, value in enumerate(data)
                ]
                parents.append(root / str(size))
                parent["receipt"] = write(parents[-1], parent["binding"], records)
            cap = root / "cap"
            pin = write(cap, header, frames)
            report = dict(binding=header, receipt=pin, audit=ev.diagnostics(frames),
                          **recompute(x, medium, short))
            output = root / "report.json"

            def verify():
                output.write_text(json.dumps(report))
                ev.verify(output, cap, pin, *parents)

            verify()
            report["decision"]["primary"] = False
            with self.assertRaisesRegex(ValueError, "decision"):
                verify()
            report["decision"]["primary"] = True
            f = cap / "pair-07.json"
            f.write_bytes(f.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "commitment"):
                verify()
            f.unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify()
