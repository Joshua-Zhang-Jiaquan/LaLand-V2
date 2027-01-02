"""Generated arrays and postings only. No archives, model imports or neural scorers."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from calibrated_cache import measure as old_measure, schema, stats as old_stats
from calibrated_cache.schema import AUDITS
from ordinary_backoff import SOURCES, wire
from single_backoff import run as original, stats as old_pair
import single_calibration as api
from single_calibration import run, stats, table


class Measurement(unittest.TestCase):
    def test_same_history_controls_and_causal_order(self):
        rng = np.random.default_rng(112)
        doc, other = rng.integers(0, 109, (2, 16384), dtype="<u4")
        doc[16124:16129] = doc[49:54]
        nll = rng.uniform(.1, 8., (3, 256))
        (observed, votes), item = run.observe(doc, nll)
        self.assertTrue(votes[0])
        for expected, value in zip(original.one(doc, nll), (observed, votes), strict=True):
            self.assertEqual(value.tobytes(), expected.tobytes())
        # Reproduce the intact part of the original three-view measurement,
        # including both other F2 controls and the exact ordering of reductions.
        records = []
        old_measure.observer(records)(doc, other, nll[2])
        full = api.reference(old_stats.summarize(records * 240))
        self.assertEqual(wire(stats.control([item["control"]] * 240)), wire(full))
        doc[-18:] += 2048
        nll[:, -18:] += 2.
        _, changed = run.observe(doc, nll)
        for field in ("adaptive", "calibrated", "votes"):
            self.assertEqual(item[field][..., :-18].tobytes(), changed[field][..., :-18].tobytes())

    def test_exact_projection_on_distinct_documents(self):
        # The old full aggregate reduces a larger matrix with a different stride.
        rng = np.random.default_rng(7822)
        rows, items = [], []
        for _ in range(240):
            t = rng.uniform(.1, 8., (len(schema.ORDER), 256))
            work = {f: int(rng.integers(10)) for f in schema.WORK}
            gains = {f: float(rng.random()) for f in schema.GAINS}
            checks = tuple(map(float, rng.random(len(AUDITS))))
            diag = {f: int(rng.integers(10)) for f in schema.DIAG}
            rows.append(dict(levels=t.mean(axis=1), work=[work]*3, gains=[gains]*3,
                             checks=[checks]*3, diagnostic=diag))
            items.append(dict(
                work=work, gains=gains, checks=checks, diagnostic=diag,
                calibrated=t[schema.ORDER.index("calibrated16")],
                constant=t[schema.ORDER.index("constant16")],
                redistributed=t[schema.ORDER.index("redistributed16")],
            ))
        expected = api.reference(old_stats.summarize(rows))
        self.assertEqual(wire(expected), wire(stats.control(items)))

    def test_different_vote_and_moved_terms(self):
        doc = np.arange(16384, dtype="<u4")
        nll = np.full((3, 256), 1.75)
        _, a = run.observe(doc, nll)
        self.assertFalse(a["votes"].any())
        np.testing.assert_array_equal(a["calibrated"], nll)
        with self.assertRaisesRegex(ValueError, "vote"):
            run._stream(doc, nll[0], *run.score.lists(doc), ~a["votes"])

        def altered(*args, **kw):
            result = old_measure.episode(*args, **kw)
            result["calibrated"][3] += 1e-15
            return result
        with patch.object(run, "episode", side_effect=altered), self.assertRaisesRegex(ValueError, "term"):
            run.observe(doc, nll)


def generated():
    g = np.random.default_rng(51)
    x = g.uniform(2., 7., (240, 3, 3, 256))
    votes = g.integers(2, size=(240, 256), dtype=np.int8).astype(bool)
    wide = x[:, 2]
    wide[:, 1] = wide[:, 0] - g.normal(.04, .1, (240, 256))
    wide[:, 2] = wide[:, 1] - g.normal(.0001, .002, (240, 256))
    adjusted = wide + g.normal(0., .03, (240, 3, 256))
    adjusted[:, 0] += np.where(votes, .03, -.01)
    prior = old_pair.panel(x, votes)
    prior["receipts"] = dict(O="a"*64, B="b"*64, L="c"*64)
    checks = np.zeros((3, 5))
    records = [dict(adaptive=w, calibrated=c, votes=v, checks=checks)
               for w, c, v in zip(wide, adjusted, votes, strict=True)]
    levels = {k: old_stats.level(adjusted[:, 2].mean(1)) for k in api.CONTROLS}
    delta = wide[:, 2] - adjusted[:, 2]
    view = dict(
        cost=dict(supported=int(votes.sum())),
        contributions={f"adaptive_{k}": old_stats.level(np.where(m, delta, 0.).mean(1))
                       for k, m in (("supported", votes), ("unsupported", ~votes))},
        audit=dict.fromkeys(AUDITS, 0.),
    )
    calibrated = dict(levels=levels, views=dict(intact=view), diagnostic={})
    data = dict(api.header(prior, calibrated), **stats.summarize(records))
    return prior, calibrated, data, wide, adjusted, votes


class Estimates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.ref, cls.z, cls.x, cls.y, cls.votes = generated()

    def test_parent_arithmetic_and_public_display(self):
        table.reconcile(self.z, self.old, self.ref)
        with patch.object(table, "parents", return_value=(self.old, self.ref)):
            text = table.render(self.z)
        self.assertIn("Gap change", text)
        self.assertNotIn("passed", text)
        self.assertNotIn("decision", self.z)
        for end in ("equal_reads", "extra_read", "change"):
            item = self.z["effects"][end]
            self.assertAlmostEqual(item["all"]["mean"],
                                   item["vote"]["mean"] + item["other"]["mean"], places=13)

    def test_pair_bootstrap_by_direct_index(self):
        # Build effects before any mean, keep each pair together, and use
        # explicit sampled indices rather than the production frequency weights.
        y, x = self.y, self.x
        gap = y[:, 0] - y[:, 1]
        columns = np.stack([gap, y[:, 1] - y[:, 2], gap - (x[:, 0] - x[:, 1])], 1)
        vote = columns * self.votes[:, None]
        matrix = np.concatenate((columns, vote, columns - vote, y), axis=1).mean(-1)
        pairs = (matrix[::2] + matrix[1::2]) / 2
        rng = np.random.default_rng(42)
        boot = np.zeros((10000, 12))
        for d in range(4):
            ids = rng.integers(30, size=(10000, 30)) + 30*d
            for i in range(30):
                boot += pairs[ids[:, i]] / 120
        q = boot[:, :9]
        mu = pairs[:, :9].mean(0)
        sd = q.std(0, ddof=1)
        critical = np.quantile((np.abs(q-mu) / sd).max(1), .95)
        self.assertAlmostEqual(critical, self.z["critical"], places=9)
        for j in range(9):
            r = self.z["effects"][api.EFFECTS[j % 3]][api.PARTS[j // 3]]
            np.testing.assert_allclose(r["band95"], [mu[j]-sd[j]*critical, mu[j]+sd[j]*critical],
                                       rtol=0, atol=2e-12)
            np.testing.assert_allclose(r["ci95"], np.quantile(q[:, j], [.025, .975]),
                                       rtol=0, atol=2e-12)
            for k,d in enumerate(SOURCES):
                self.assertAlmostEqual(r["by_domain"][d], pairs[30*k:30*k+30, j].mean(), places=12)
        for k, a, b, d in (("equal_reads", 9, 10, 9), ("extra_read", 10, 11, 11)):
            ratios = 100 * (boot[:, a] - boot[:, b]) / boot[:, d]
            np.testing.assert_allclose(self.z["relative"][k]["percent_ci95"],
                                       np.quantile(ratios, [.025, .975]), rtol=0, atol=2e-11)

    def test_degenerate_and_missing_inputs(self):
        z = np.zeros((3, 256))
        row = dict(adaptive=z, calibrated=z, votes=np.zeros(256, bool), checks=np.zeros((3, 5)))
        out = stats.summarize([row] * 240)
        self.assertEqual(out["critical"], 0.)
        self.assertEqual(out["effects"]["change"]["all"]["band95"], [0., 0.])
        self.assertIsNone(out["relative"]["extra_read"]["percent_ci95"])
        with self.assertRaises(ValueError):
            stats.summarize([row] * 239)
        with self.assertRaises(ValueError):
            stats.summarize([dict(row, votes=z[0])] * 240)

    def test_corruption(self):
        for path, value in (("critical", 0.), ("selection", True), ("decision", {}),
                            ("effects.change.all.mean", 0.5), ("effects.extra_read.vote.ties", True),
                            ("cells.all.adaptive.L.mean", 5.), ("effects.equal_reads.other.band95", [0., 0.]),
                            ("cells.vote.calibrated.L.by_domain.math", 0.),
                            ("relative.extra_read.percent", 3.), ("audit.L.max_error", 1e-14),
                            ("cells.vote.n", 0), ("audit.B.native_excess", 8.),
                            ("receipts.O", "f" * 64), ("intact", "0"*64)):
            z = deepcopy(self.z)
            *parts, last = path.split(".")
            obj = z
            for key in parts:
                obj = obj[key]
            obj[last] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                table.reconcile(z, self.old, self.ref)

    def test_wrong_receipts_and_replay_drift(self):
        # No private reader is reachable here. Replace the entire private replay
        # boundary and ensure the caller fails before accepting either parent.
        args = dict(backoff=None, calibrated=None, backoff_sha256=None, calibrated_sha256=None,
                    original_receipt="a"*64, converted_receipt="b"*64, ordinary_receipt="c"*64)
        with (patch.object(run, "parents", return_value=(self.old, self.ref)),
              patch.object(run, "bind") as private, patch.object(run, "control", return_value={})):
            with self.assertRaisesRegex(ValueError, "wrong term"):
                run.collect(**dict(args, converted_receipt="d"*64))
            private.assert_not_called()
            private.return_value.return_value = {}
            with self.assertRaisesRegex(ValueError, "adaptive replay"):
                run.collect(**args)
            private.return_value.return_value = self.old
            with self.assertRaisesRegex(ValueError, "prior intact"):
                run.collect(**args)

    def test_canonical_pins(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as where:
            path = Path(where) / "generated.json"
            path.write_bytes(wire(self.z))
            self.assertEqual(api.canonical(path, api.digest(self.z)), self.z)
            with self.assertRaises(ValueError):
                api.canonical(path, "0" * 64)
            path.write_bytes(wire(self.z) + b" ")
            from hashlib import sha256
            with self.assertRaises(ValueError):
                api.canonical(path, sha256(path.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                api.parents(backoff=path, backoff_sha256="0" * 64, calibrated=path,
                            calibrated_sha256="1" * 64)
