"""Generated summaries and temporary review replicas. No model or documents."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ar_results import generation as g


def _metric(values, *, rate=False):
    points = dict(zip(g.ARMS, values, strict=True))

    def summary(x):
        margin = 0.05 if rate and 0 < abs(x) < 1 else 0.0
        return dict(estimate=x, ci95=[x - margin, x + margin])

    contrasts = {}
    for name in g.CONTRASTS:
        a, b = name.split("_minus_")
        contrasts[name] = summary(points[a] - points[b])
    return dict(arms={name: summary(x) for name, x in points.items()}, contrasts=contrasts)


def _group(docs, queries, tokens, kind):
    # Loss adds a constant per query to a per-token cost. At unequal lengths
    # only token-weighted pooling will reconstruct the overall mean.
    removed = kind == "removed"
    cost = (0.0 if kind == g.NET else 1.0) + (0.0 if removed else queries / tokens)
    return dict(
        documents=docs,
        queries=queries,
        tokens=tokens,
        first=_metric([0.0 if removed else 1.0] * 4, rate=True),
        exact=_metric([0.0] * 4 if removed else [0.0, 0.25, 0.5, 0.75], rate=True),
        loss=_metric([cost] * 4),
    )


def _synthetic():
    linked = dict(
        overall=_group(32, 512, 1999, "linked"),
        languages=dict(
            english=_group(16, 256, 994, "linked"), chinese=_group(16, 256, 1005, "linked")
        ),
        tasks={name: _group(8, 128, 463 if name == "math" else 512, "linked") for name in g.TASKS},
    )
    single = {
        kind: dict(
            overall=_group(40, 40, 160, kind),
            languages={name: _group(20, 20, 80, kind) for name in g.LANGUAGES},
        )
        for kind in ("intact", "removed", g.NET)
    }
    transitions = {}
    for label in g.GROUPS:
        cell = (linked if label == "linked" else single[label])["overall"]
        counts = {}
        for metric in g.METRICS:
            counts[metric] = {}
            for name, point in cell[metric]["contrasts"].items():
                gain = round(point["estimate"] * cell["queries"])
                counts[metric][name] = dict(gains=gain, losses=0, ties=cell["queries"] - gain)
        transitions[label] = counts
    return dict(seed=20261230, draws=10000, linked=linked, single=single, transitions=transitions)


class GenerationChecks(unittest.TestCase):
    def test_complete_grid_with_unequal_answer_lengths(self):
        g._results(_synthetic())

    def test_malformed_inventory(self):
        for change in (
            lambda d: d.update(draws=10000.0),
            lambda d: d.update(examples=[]),
            lambda d: d["linked"]["languages"]["english"].update(tokens=995),
            lambda d: d["linked"]["tasks"]["math"].update(documents=4),
            lambda d: d["single"]["intact"]["languages"].pop("english"),
            lambda d: d["transitions"]["linked"]["first"].pop("two_minus_project"),
        ):
            data = _synthetic()
            change(data)
            with self.assertRaises(ValueError):
                g._results(data)

    def test_contrasts_intervals_and_case_fields(self):
        for update in (
            dict(estimate=0.0),
            dict(estimate=float("nan")),
            dict(ci95=[False, 0.5]),
            dict(ci95=[0.3, 0.1]),
            dict(ci95=[0.1, 1.2]),
            dict(ci95=[0.1, 0.2777777]),
            dict(answers=[]),
        ):
            data = _synthetic()
            data["linked"]["overall"]["exact"]["contrasts"]["two_minus_one"].update(update)
            with self.assertRaises(ValueError):
                g._results(data)

    def test_pooled_loss_and_net_subtraction(self):
        data = _synthetic()
        data["linked"]["overall"]["loss"] = _metric([1.25] * 4)
        with self.assertRaises(ValueError):
            g._results(data)
        data = _synthetic()
        net = data["single"][g.NET]
        for row in [net["overall"], *net["languages"].values()]:
            row["loss"] = _metric([0.5] * 4)
        with self.assertRaises(ValueError):
            g._results(data)

    def test_correct_first_required_at_each_percentile(self):
        cell = _synthetic()["linked"]["overall"]
        cell["first"] = _metric([0.75] * 4, rate=True)
        cell["first"]["arms"]["two"]["ci95"][0] = 0.65
        with self.assertRaises(ValueError):
            g._cell(cell, 32, 512, 1999, False)

    def test_transition_counts_and_disagreements(self):
        for edit in (
            dict(gains=True),
            dict(ties=383),
            dict(gains=127, losses=1),
            dict(gains=257, losses=129, ties=126),
        ):
            data = _synthetic()
            data["transitions"]["linked"]["exact"]["two_minus_one"].update(edit)
            with self.assertRaises(ValueError):
                g._results(data)

    def test_paired_disagreements_obey_triangle_inequality(self):
        data = _synthetic()
        # Two and project cannot differ on 258 items when each differs from one on 128.
        data["transitions"]["linked"]["exact"]["two_minus_project"].update(
            gains=257, losses=1, ties=254
        )
        with self.assertRaises(ValueError):
            g._results(data)

    def test_joint_exact_success_requires_joint_first_success(self):
        data = _synthetic()
        linked = data["linked"]
        for cell in [linked["overall"], *linked["languages"].values(), *linked["tasks"].values()]:
            cell["first"] = _metric([0.75] * 4, rate=True)
        # The same 384 queries have a correct first ID in every arm. Two
        # uses all 384 exact hits, so no other arm can lose an exact hit to two.
        for contrast in ("two_minus_one", "two_minus_project"):
            row = data["transitions"]["linked"]["exact"][contrast]
            row["gains"] += 1
            row["losses"] += 1
            row["ties"] -= 2
        with self.assertRaises(ValueError):
            g._results(data)

    def test_generation_identity_and_seal(self):
        row = dict(
            sources={"generation": {"part": "generation"}},
            seals={"generation": "b" * 64},
            results=_synthetic(),
        )
        with self.assertRaises(ValueError):
            g.verify(row)
        row["seals"]["generation"] = "not-a-seal"
        with self.assertRaises(ValueError):
            g.verify(row)

    def test_require_distinct_canonical_replicas_and_registered_source(self):
        raw = g.encode(_synthetic())
        pin = sha256(raw).hexdigest()
        with TemporaryDirectory() as folder:
            a, b = (Path(folder).resolve() / s for s in ("a", "b"))
            a.write_bytes(raw)
            b.hardlink_to(a)
            with self.assertRaises(ValueError):
                g._matched(a, b, pin)
            b.unlink()
            b.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                g._matched(a, b, pin)
            a.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                g._matched(a, b, sha256(raw + b" ").hexdigest())
            a.write_bytes(raw)
            b.write_bytes(raw)
            with self.assertRaises(ValueError):
                g._matched(a, b, "0" * 64)
            self.assertEqual(g.encode(g._matched(a, b, pin)), raw)
            with self.assertRaises(ValueError):
                g.export(a, b, pin)
