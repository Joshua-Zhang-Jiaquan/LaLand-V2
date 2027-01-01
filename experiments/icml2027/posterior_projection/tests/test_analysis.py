"""Independent checks of view identity, horizon, decision and resampling unit."""

from unittest import TestCase
import numpy as np

from posterior_projection import analysis as a
from mass_floor import scoring
from suffix_cache.index import Index


def example():
    rng = np.random.default_rng(42)
    ids = rng.integers(1, 7, 4096)
    ids[1700:1956] = ids[-256:]
    buf = Index(len(ids))
    rows = []
    for i, token in enumerate(ids):
        if i >= len(ids) - 256:
            rows.append(buf.lookup())
        buf.append(int(token))
    loss = np.full(256, 3.0)
    prior, _ = scoring.episode(rows, 2200, ids, loss)
    return a.score(rows, 2200, ids, loss, prior)


class Tests(TestCase):
    def test_matched_on_actual_lookup(self):
        e = example()
        z = a.aggregate([[e] * 3] * 40, development=True)
        self.assertEqual(z["criteria"], {"joint": False, "distant": False})
        self.assertEqual(z["contrasts"]["exchanged"]["ties"], 20)
        self.assertEqual(z["levels"]["line"]["intact"]["above"], 0)
        self.assertGreater(z["levels"]["projected"]["intact"]["constraints"], 0)
        early = a.aggregate([[e, a.blocked_view(e), e]] * 72, development=False)
        self.assertIsNone(early["criteria"])
        self.assertEqual(early["contrasts"]["truncated"], early["contrasts"]["buffer"])

    def test_known_pair_effects(self):
        def one(j, which):
            losses = {key: np.ones(256) for key in a.POLICIES}
            losses["projected"] -= float(j % 10 + 1) * 0.01 if which == 0 else 0
            events = dict(constraints=0, bounded=0, stops=0)
            return losses, dict(line=events, projected=events)

        obs = [[one(i // 2, j) for j in range(3)] for i in range(40)]
        r = a.aggregate(obs, development=True)
        self.assertEqual(r["criteria"], dict(joint=True, distant=True))
        v = r["contrasts"]["line"]
        self.assertAlmostEqual(v["mean"], 0.055)
        self.assertAlmostEqual(v["without_largest"], (1.1 - 0.29) / 17)
        g = np.random.Generator(np.random.PCG64(42))
        draws = (
            np.array([g.integers(1, 11, size=(10000, 10)) for _ in range(2)]).mean(
                (0, 2)
            )
            / 100
        )
        self.assertAlmostEqual(
            r["simultaneous_radius"], np.quantile(abs(draws - 0.055), 0.95)
        )
        for bad in (obs[:-1], [obs[0][:-1], *obs[1:]]):
            with self.assertRaises(ValueError):
                a.aggregate(bad, development=True)
        obs[0][1][0]["buffer"][0] = 0
        with self.assertRaises(ValueError):
            a.aggregate(obs, development=True)
        obs[0][1][0]["buffer"][0] = 1.0
        obs[0][1][0]["projected"][2] += 0.18
        with self.assertRaises(ValueError):
            a.aggregate(obs, development=True)
