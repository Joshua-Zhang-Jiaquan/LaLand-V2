from collections import Counter
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest
from parent_lengths import DOMAINS, HERE, TARGETS, key
from parent_lengths import supply as s


def test_inclusive_limits_and_rejection():
    v = np.asarray(
        [0, 1023, 1024, 65535, 65536, 131072, 262144, 524288, s.LIMIT, s.LIMIT + 1],
        dtype=np.int64,
    )
    a = s.histogram(v)
    assert a == Counter(
        rows=10,
        too_short=2,
        within_limits=7,
        over_limit=1,
        **{"65536": 5, "131072": 4, "262144": 3, "524288": 2},
    )
    for x in (v[:0], v.astype(float), v[:, None], np.array([-1])):
        with pytest.raises(ValueError, match="invalid lengths"):
            s.histogram(x)


def test_only_registered_lengths(monkeypatch):
    calls = []

    def read(i, columns, use_threads):
        calls.append((i, columns, use_threads))
        return SimpleNamespace(
            num_rows=2,
            column=lambda n: SimpleNamespace(
                null_count=0, to_numpy=lambda: np.array([1024, 65536])
            ),
        )

    source = "en_fixture"

    def validate(meta, src):
        assert meta.num_rows == 2 and src == source

    monkeypatch.setattr(s, "validate_source", validate)
    db = SimpleNamespace(
        num_row_groups=5,
        schema=SimpleNamespace(
            names=["unit_dir", "offset", "length", "n_target", "source"]
        ),
        metadata=SimpleNamespace(row_group=lambda i: SimpleNamespace(num_rows=2)),
        read_row_group=read,
    )
    x = s.scan(db, {3: source})
    assert calls == [(3, ["length"], False)] and x["en"]["65536"] == 1
    with pytest.raises(ValueError, match="unknown group"):
        s.scan(db, {-1: source})
    with pytest.raises(ValueError, match="domain mismatch"):
        s.scan(db, {0: "extra_fixture"})
    assert len(calls) == 1


def test_excluded_training_and_no_reuse_match_brute_force():
    seen = [65536, 131072, 524288]
    for other in (
        [524288],
        [524288, 262144, 65536],
        [524288, 524288, 131072, 1024],
        [],
    ):
        a = s.histogram(np.array(seen + other))
        b = s.histogram(np.array(seen))
        domains = {d: a for d in DOMAINS}
        slots = {
            d: {str(w): dict(plain_slots=1, eligible=b[str(w)]) for w in TARGETS}
            for d in DOMAINS
        }
        old = {
            d: dict(
                parent=dict(
                    members=len(seen),
                    windows={
                        k: dict(members=v["eligible"]) for k, v in slots[d].items()
                    },
                )
            )
            for d in DOMAINS
        }
        rec = s.bound(domains, old, slots)
        feas = (
            p
            for p in itertools.product((0, *TARGETS), repeat=len(other))
            if all(a <= b for a, b in zip(p, other))
            and all(p.count(w) <= 1 for w in TARGETS)
        )
        best = max(tuple(p.count(w) for w in reversed(TARGETS)) for p in feas)
        for n, w in zip(best, reversed(TARGETS)):
            assert rec["windows"][str(w)]["widest_first_ceiling"] == len(DOMAINS) * n
        slots["qa"]["524288"]["eligible"] += 1
        with pytest.raises(ValueError, match="inconsistent"):
            s.bound(domains, old, slots)


def test_admitted_ceiling_artifact():
    p = json.loads((HERE / "supply.json").read_bytes())
    assert p["code"] == key(HERE / "supply.py")
    assert p["inputs"]["prior"] == s.PINS and all(
        key(HERE / f) == v for f, v in s.PINS.items()
    )
    assert p["groups"] == 540 and p["projected_columns"] == ["length"]
    assert p["sizes"] == dict(
        rows=21673712, too_short=17752531, over_limit=1, within_limits=3921180
    )
    assert p["windows"]["524288"]["raw"] == p["windows"]["524288"]["ordinary"] == 4
    assert [
        p["windows"][str(w)]["widest_first_ceiling"] for w in reversed(TARGETS)
    ] == [0, 70, 944, 2364]
    for keyname, summary in p["windows"].items():
        assert Counter(summary) == sum(
            (Counter(x["windows"][keyname]) for x in p["by_domain"].values()), Counter()
        )
        assert (
            summary["minimum_shortfall"] + summary["widest_first_ceiling"]
            == summary["slots"]
        )
