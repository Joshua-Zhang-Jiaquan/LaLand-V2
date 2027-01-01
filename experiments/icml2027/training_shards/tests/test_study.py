from types import SimpleNamespace
from unittest import TestCase
from training_shards.study import mix, roster


def group(path="/w", source="en_text", max_n=300000, target=0):
    def stat(v):
        a, b = v if isinstance(v, tuple) else (v, v)
        return SimpleNamespace(
            statistics=SimpleNamespace(min=a, max=b, has_min_max=True, null_count=0)
        )

    values = (path, 0, (4, max_n), target, source)
    return SimpleNamespace(column=lambda k: stat(values[k]))


def db(*groups):
    return SimpleNamespace(
        num_row_groups=len(groups),
        metadata=SimpleNamespace(row_group=lambda i: groups[i]),
        schema=SimpleNamespace(
            names=["unit_dir", "offset", "length", "n_target", "source"]
        ),
    )


class TestRoster(TestCase):
    def setUp(self):
        self.ref = dict(
            excluded_paths=["/excluded/tokens.u32"],
            ranges=[
                [1, "en_text", 0, "/prior/tokens.u32", 0, 1000000],
                [2, "en_other", 0, "/prior/tokens.u32", 0, 1],
            ],
        )

    def test_only_same_positive_source_and_path(self):
        self.assertEqual(mix(self.ref), {"en_text"})
        d = db(
            group(),
            group("/w-more"),
            group(source="en_other"),
            group(source=("en_text", "en_other")),
            group(target=(0, 1)),
            group(target=1),
            group(max_n=1023),
            group(("/w", "/z")),
            group(),
        )
        self.assertEqual(roster(d, {0: "en_text"}, self.ref), (1, {8: "en_text"}))

    def test_reject_excluded_or_unverified_native(self):
        for x in (
            group("/prior"),
            group("/excluded"),
            group(source="en_unsupported"),
            group(target=1),
            group("relative"),
        ):
            with self.assertRaises(ValueError):
                roster(db(x), {0: "en_text"}, self.ref)
        with self.assertRaises(ValueError):
            roster(db(group(source="en_other")), {0: "en_other"}, self.ref)

    def test_siblings_already_present(self):
        d = db(group(), group(), group("/u"))
        self.assertEqual(roster(d, {0: "en_text", 1: "en_text"}, self.ref), (1, {}))
