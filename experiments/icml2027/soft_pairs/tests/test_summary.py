"""Six generated in-memory receipts. Neither Torch nor NumPy is needed here."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from soft_pairs import summary as s, table
from soft_pairs.preset import encode


def digest(value):
    return sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


class Memory:
    def __init__(self, data):
        self.data = data

    def __truediv__(self, name):
        return Memory(self.data[name])

    def is_dir(self):
        return type(self.data) is dict

    def is_file(self):
        return type(self.data) is bytes

    def stat(self):
        return SimpleNamespace(st_mode=0o600)

    def resolve(self):
        return self

    def open(self, mode):
        return BytesIO(self.data)


def hashes(view):
    return [[digest(f"{view}-{i}-{j}") for j in range(4)] for i in range(12)]


def example(fit, view, kind, solved=False):
    groups = []
    for layout in hashes(view):
        rows = []
        for q in layout:
            z = [[0.]*96 for _ in range(4)]
            for x, k in zip(z, (91, 90, 90, 91)):
                x[k if solved else 90] = 6.
            rows.append(dict(digest=q, hits=[kind != "no_memory"]*4, logits=z))
        groups.append(rows)
    return dict(fit=fit, view=view, kind=kind, rows=groups,
                change=dict(future=0., permutation=0., no_memory=0.))


def fixture(key):
    arm, branch = s.ROSTER[key]
    weight = ("opaque binary "+key).encode()
    extra = 0 if branch == "native" else 1280
    fit = encode(dict(recipe=s.protocol(arm, branch), weights=digest(weight),
                      start=digest("shared") if extra else s.INITIAL,
                      end=digest("end"+key), parameters=58851+extra, extra=extra,
                      training=dict(misses=0, losses=[2.]*192, norms=[1., 2.]*96)))
    obj = {"weights.pt": weight, "fit.json": fit}
    index = dict(fit=digest(fit), files={})
    for v, k in s.conditions(arm, branch):
        filename = f"{v}-{k}.json"
        solved = key == "P2-joint" and v == "split" and k == "intact"
        obj[filename] = encode(example(digest(fit), v, k, solved))
        index["files"][filename] = digest(obj[filename])
    obj["index.json"] = encode(index)
    return Memory(obj), digest(obj["index.json"])


def constant_interval(x):
    # Every generated layout has the same NLL. All resamples agree.
    assert len(x) == 12 and len(set(x)) == 1
    return [x[0], x[0]]


def generated():
    roots, receipts = zip(*(fixture(k) for k in s.ROSTER))

    def panel(i, v):
        return [SimpleNamespace(q=SimpleNamespace(digest=lambda d=d: d)) for d in hashes(v)[i]]

    with patch.object(s, "Path", lambda x: x if isinstance(x, Memory) else Path(x)), \
         patch.object(s, "inventory", return_value=s.EXPECTED), patch.object(s, "panel", panel), \
         patch.object(s, "_bootstrap", return_value=constant_interval):
        return s.report(roots, receipts)


class TestPrivateChecks(TestCase):
    def test_untrusted_receipts(self):
        root, receipt = fixture("P1-native")
        expected = {k: hashes(k) for k in s.VIEWS}
        for field in ("weights.pt", "fit.json", "index.json", "split-intact.json"):
            old = root.data[field]
            root.data[field] += b" "
            with self.subTest(filename=field), self.assertRaises(ValueError):
                s._student(root, "P1-native", receipt, expected, {}, {})
            root.data[field] = old
        with self.assertRaises(ValueError):
            s._student(root, "P2-native", receipt, expected, {}, {})
        root.stat = lambda: SimpleNamespace(st_mode=0o755)
        with self.assertRaises(ValueError):
            s._student(root, "P1-native", receipt, expected, {}, {})

    def test_order_and_controls(self):
        def check(obj):
            return s._probe(obj, "fit", "split", "no_memory", hashes("split"), {})

        obj = example("fit", "split", "no_memory")
        obj["rows"][0][0]["logits"][0][2] = 2.**-18
        with self.assertRaises(ValueError):
            check(obj)
        obj["change"]["no_memory"] = 2.**-18
        check(obj)
        for action in (lambda r: r["rows"][0].reverse(),
                       lambda r: r["rows"][1][2]["logits"][1].pop(),
                       lambda r: r["rows"][2][3]["hits"].__setitem__(1, True),
                       lambda r: r["change"].update(permutation=1e-7),
                       lambda r: r.update(fit="wrong")):
            z = deepcopy(obj)
            action(z)
            with self.assertRaises(ValueError):
                check(z)

    def test_miss_is_retained_and_matched(self):
        obj = example("fit", "split", "intact")
        hits = {}
        obj["rows"][0][0]["hits"][0] = False
        row, values = s._probe(obj, "fit", "split", "intact", hashes("split"), hits)
        self.assertEqual((row["hits"], row["rows"], len(values)), (191, 192, 12))
        obj["rows"][0][0]["hits"][0] = True
        with self.assertRaises(ValueError):
            s._probe(obj, "fit", "split", "intact", hashes("split"), hits)

    def test_pairs_are_subtracted_before_resampling(self):
        x = [1., 2.]*6
        y = [2., 1.]*6
        row = {"complete": 3}
        out = s.compare((row, x), (row, y), lambda z: [min(z), max(z)])
        self.assertEqual(out["ci95"], [-1., 1.])
        self.assertEqual((out["positive"], out["negative"], out["tied"]), (6, 6, 0))


class TestPublicChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generated()

    def reject(self, path, value):
        obj = deepcopy(self.data)
        node = obj
        *names, key = path.split("/")
        for k in names:
            node = node[k]
        node[key] = value
        with self.subTest(key=path), self.assertRaises(ValueError):
            table.verify(obj)

    def test_matched_signs_full_coverage_and_no_raw_rows(self):
        text = table.render(self.data)
        self.assertIn("P2 primary split-offset test — pass", text)
        self.assertIn("P1-native − P2-native", text)
        self.assertFalse(self.data["tests"]["P1"]["passed"])
        self.assertEqual(len(self.data["views"]["fresh"]["paired"]), 7)
        self.assertEqual(sum(map(len, self.data["fixed"].values())), 15)
        self.assertGreater(self.data["fixed"]["P2-joint"]["marginal"]["minus_intact"]["mean"], 0)
        self.assertEqual(self.data["fits"]["P2-marginal"]["clipped"], 96)
        raw = encode(self.data)
        for forbidden in (b"logits", b"opaque binary", b'"losses"', b'"norms"', b"weights.pt"):
            self.assertNotIn(forbidden, raw)
        with patch.object(table, "Path", return_value=Memory(raw)):
            self.assertIn(digest(raw), table.report("synthetic", digest(raw)))
        with patch.object(table, "Path", return_value=Memory(raw)), self.assertRaises(ValueError):
            table.report("synthetic", "f"*64)

    def test_both_gate_requirements_are_strict(self):
        x = deepcopy(self.data)
        effect = x["views"]["split"]["paired"]["P2-native minus P2-joint"]
        effect.update(positive=11, negative=1, ci95=[0., 10.])
        x["tests"]["P2"].update(positive_lower_bounds=False, passed=False)
        table.verify(x)
        cells = {}
        for key, (arm, branch) in s.ROSTER.items():
            # A lower-loss joint model without additional complete layouts.
            loss = 1. if branch == "joint" else 2.
            cells[key] = {(v, k): (dict(complete=1), [loss]*12)
                          for v, k in s.conditions(arm, branch)}
        test = s.reduce_panels(cells, constant_interval)["tests"]["P2"]
        self.assertEqual(test, dict(positive_lower_bounds=True, more_complete=False, passed=False))

    def test_corrupt_aggregate(self):
        for key, value in (("generated", 1), ("credit_hours", False), ("panel", "other"),
                           ("fits/P1-native/start", digest("shared")),
                           ("fits/P2-joint/start", digest("unmatched")),
                           ("fits/P1-marginal/files/split-off.json", digest("altered")),
                           ("fits/P1-joint/extra", 1024), ("fits/P2-joint/clipped", 193),
                           ("tests/P2/passed", False), ("tests/P1/positive_lower_bounds", True),
                           ("views/split/scores/P2-joint/name_changes/double/changed", 2),
                           ("views/split/paired/P2-native minus P2-joint/ci95", [0., 4.]),
                           ("views/fresh/paired/P1-joint minus P2-joint/negative", 1),
                           ("fixed/P1-native/no_memory/score/hits", 1),
                           ("fixed/P2-native/no_feedback/score/change/future", 1.0),
                           ("fixed/P2-joint/off/minus_intact/extra_complete", -12)):
            self.reject(key, value)
