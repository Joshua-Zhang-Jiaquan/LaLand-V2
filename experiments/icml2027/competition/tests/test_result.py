"""Release checks on the four published files. Tampering stays in memory."""

from hashlib import sha256
import json
from unittest import TestCase

from competition import check_result as check


def _sign(panel):
    body = {k: v for k, v in panel.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    panel["sha256"] = sha256(raw).hexdigest()


class PublicResult(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {k: (check._HERE / k).read_bytes() for k in check.PINS}

    def test_release(self):
        s = check.verify()
        self.assertEqual(s["parameters_per_fit"], 1168)
        self.assertEqual((s["contrast_slices"], s["simultaneous_intervals"]), (100, 20))
        self.assertLess(s["maximum_level_error"], 1e-14)
        self.assertLess(s["critical_differences"]["loss"], 1e-12)
        self.assertEqual(s["critical_differences"]["hit"], 0.)
        for mode, h in s["training"].items():
            self.assertEqual((h["updates"], h["targets"]), (1536, 1572864), mode)
        self.assertEqual(s["training_validation"]["O"]["hits"], 4772)
        self.assertEqual(s["recommended"], "O")
        self.assertEqual(s["decisions"], dict(one_step_fallback=True, refresh_priority=False,
                                              fixed_pool_over_S=True, refresh_over_R=True))
        self.assertEqual({k for k, v in s["material"].items() if v},
                         {"S->O", "S->F", "S->U", "A->U", "B->U", "R->U"})
        self.assertAlmostEqual(s["one_step_share_percent"], 94.0440985825, places=9)
        self.assertAlmostEqual(s["refresh_over_one_step_nats"], .0046048859322, places=11)

    def test_external_pins_cover_all_bytes(self):
        for key, data in self.data.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "public file digest"):
                check._decode({**self.data, key: data+b" "})
        # Revising the aggregate's internal digest must not sidestep the release pins.
        result = json.loads(self.data["result.json"])
        panel = result["comparison"]
        panel["loss"]["effects"][0]["pointwise"][0] += 1.e-9
        _sign(panel)
        raw = json.dumps(result, sort_keys=True, indent=2).encode()
        with self.assertRaisesRegex(ValueError, "public file digest"):
            check._decode({**self.data, "result.json": raw})

    def test_fit_and_lineage(self):
        for path, bad, expected in (
            ("0.source.initial", "0"*64, "initialization"),
            ("0.source.order", "0"*64, "order"),
            ("0.modes.fixed.19.step", 960+1, "schedule"),
            ("0.modes.once.2.rate_last", .2, "learning rates"),
            ("0.modes.update.0.clipped", 1, "clipping"),
            ("0.replayed", [1490, 1536], "replay"),
            ("1.binding.fit", "0"*64, "linkage"),
            ("1.binding.records", "0"*64, "linkage"),
            ("1.binding.parameters.once", "0"*64, "inputs"),
            ("1.binding.order", "0:48", "linkage"),
            ("1.binding.dependencies", {"competition/DESIGN.md": "0"*64}, "source"),
            ("2.binding.train_validation", "0"*64, "linkage"),
            ("2.binding.model.fixed", "0"*64, "inputs"),
            ("2.binding.prior.step", 11777, "panel"),
            ("2.linked_targets", "0"*64, "targets"),
        ):
            args = check._decode(self.data)
            obj = args
            *keys, last = path.split(".")
            for name in keys:
                obj = obj[int(name) if name.isdigit() else name]
            obj[last] = bad
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, expected):
                check._checks(*args)

    def test_support_validation_and_replay(self):
        for tag in ("mass", "prefix", "vs_stable", "refresh_changed", "comparisons", "mutations"):
            for index in (1, 2):
                args = check._decode(self.data)
                args[index]["work"][tag] += 1
                with self.subTest(tag=tag, panel=index), self.assertRaises(ValueError):
                    check._checks(*args)
        for name in ("critical", "maximum", "effects", "constant"):
            args = check._decode(self.data)
            args[2]["independent"]["loss"][name] += 1
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "independent"):
                check._checks(*args)

    def test_independent_reconstruction_even_with_resigned_summary(self):
        for label in ("level", "hits", "loss", "hit", "displacement", "vote", "sd", "bounds",
                      "gating", "decision", "order", "pointwise"):
            args = check._decode(self.data)
            p = args[2]["comparison"]
            loss, hit = p["loss"]["effects"][0], p["hit"]["effects"][0]
            if label == "level":
                p["readers"]["S"]["domains"]["Chinese"]["nll"] += .002
            elif label == "hits":
                p["readers"]["B"]["hits"] += 2
            elif label == "loss":
                loss["domains"]["math"] -= .001
            elif label == "hit":
                hit["domains"]["QA"] += 1/4096
            elif label == "displacement":
                hit["by_domain"]["QA"]["transitions"]["gains"] += 1
            elif label == "vote":
                loss["wins"] -= 1
                loss["losses"] += 1
            elif label == "sd":
                loss["sd"] *= 1.01
            elif label == "bounds":
                hit["simultaneous"][1] -= 1.e-9
            elif label == "gating":
                p["material"]["O->U"] = True
            elif label == "decision":
                p["decisions"]["refresh_priority"] = True
            elif label == "order":
                p["loss"]["effects"].reverse()
            else:
                loss["pointwise"][0] = 1.
            _sign(p)
            with self.subTest(label=label), self.assertRaises(ValueError):
                check._checks(*args)

    def test_decision_boundaries(self):
        loss = dict(mean=.01, descriptive=False, simultaneous=[.001, .019])
        hit = dict(descriptive=False, simultaneous=[-.02, 0.])
        self.assertTrue(check._material(loss, hit))
        self.assertFalse(check._material(dict(loss, mean=.01-1.e-14), hit))
        self.assertFalse(check._material(dict(loss, simultaneous=[0., .02]), hit))
        self.assertFalse(check._material(dict(loss, descriptive=True), hit))
        lower = dict(hit, simultaneous=[-.02, -1.e-14])
        self.assertFalse(check._material(loss, lower))
        self.assertTrue(check._material(loss, dict(lower, descriptive=True)))

    def test_internal_digest_and_table(self):
        a, b, c, table = check._decode(self.data)
        with self.assertRaisesRegex(ValueError, "table"):
            check._checks(a, b, c, table[:-1])
        c["comparison"]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "comparison digest"):
            check._checks(a, b, c, table)
