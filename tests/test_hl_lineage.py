"""Independent stage and schedule checks using small SQLite ledgers."""

import sqlite3
from types import SimpleNamespace

import pytest

from laland.data import MIX, checksum
from laland.hl_checkpoint import publish
from laland.hl_config import recipe
from laland.hl_context import ancestors, disjoint
from laland.hl_data import Corpus, replay, require_scheduled_sources
from laland.hl_train import check_destination, scheduled_exposure


def test_consumed_range_excludes_tail_and_later_batches(tmp_path):
    db = sqlite3.connect(":memory:")
    db.executescript("""
    CREATE TABLE docs(doc,src,length,masks,task,split,reason,rank);
    CREATE TABLE pieces(split,win,doc,pos,n,mask);
    CREATE TABLE batches(batch,targets);
    CREATE TABLE exposure(batch,src,positions,targets);
    """)

    def add(i, s, n):
        db.execute("INSERT INTO docs VALUES (?,?,?,'[]','plain','train','',?)", (i, s, n, i))

    add(0, "en_cc", 524288)
    for i, s in enumerate(MIX, 1):
        add(i, s, 20)
    partial = replay(db, 4096, False)["train"]
    assert len(partial["sources"]) == 11
    assert partial["tail"]["positions"] == 220
    with pytest.raises(ValueError, match="scheduled batches"):
        require_scheduled_sources(partial["scheduled"])
    add(12, "en_cc", 524288 - 220)
    add(13, "en_cc", 524288)
    add(14, "zh_cc", 42)
    store = Corpus.__new__(Corpus)
    store.db = db
    store.report = dict(splits=replay(db, 4096, True))
    run = dict(phase="train", config=recipe("pilot"), branch=0, origin=0, horizon=3)
    args = SimpleNamespace(steps=1, out=tmp_path, resume=None, parent=None, foundation=None)
    with pytest.raises(ValueError, match="scheduled batches"):
        check_destination(args, run, store)
    args.steps = 2
    assert check_destination(args, run, store) is None
    full = scheduled_exposure(args, run, store, None)
    assert full["cumulative"]["positions"] == 1048576 and full["unused"]["positions"] == 524288
    assert full["tail"]["targets"] == 41
    args.steps = 3
    r = scheduled_exposure(args, run, store, ({"step": 2}, {}))
    assert r["start_batch"] == 2 and set(r["remaining"]["sources"]) == {"en_cc"}
    assert r["cumulative"]["positions"] == 3 * 524288


def ledger(path, rows):
    path.mkdir()
    file = path / "ledger.sqlite"
    db = sqlite3.connect(file)
    db.executescript(
        "CREATE TABLE docs(doc,grp,content,split,reason);CREATE TABLE pieces(doc,split,win);"
        "CREATE TABLE exposure(batch,positions);INSERT INTO exposure VALUES (0,524285),(1,524288);"
    )
    for doc, grp, content, split, reason, win in rows:
        db.execute("INSERT INTO docs VALUES (?,?,?,?,?)", (doc, grp, content, split, reason))
        if not reason:
            db.execute("INSERT INTO pieces VALUES (?,?,?)", (doc, split, win))
    db.commit()
    db.close()
    publish(
        path / "manifest.json",
        dict(
            complete=True,
            fixture=False,
            ledger=checksum(file),
            width=4096,
            splits=dict(train=dict(windows=256)),
        ),
    )
    return checksum(path / "manifest.json")


@pytest.mark.parametrize(
    "prior_split,new_split,reason,win,field",
    [
        ("confirmation", "train", "", 0, "doc"),
        ("test", "train", "", 0, "grp"),
        ("dev", "train", "", 0, "content"),
        ("train", "train", "", 5, "content"),
        ("train", "dev", "", 0, "doc"),
        ("train", "train", "prior_holdout", 0, "grp"),
        ("train", "train", "benchmark", 0, "content"),
        ("dev", "confirmation", "", 0, "grp"),
        ("train", "train", "", 128, None),
        ("dev", "dev", "", 0, None),
    ],
)
def test_ancestor_conflicts(tmp_path, prior_split, new_split, reason, win, field):
    first = ledger(tmp_path / "first", [("old", "group", "same", prior_split, reason, win)])
    second = ledger(tmp_path / "second", [("other", "other", "other", "train", "", 0)])
    parent = dict(
        step=2,
        run=dict(
            data=second,
            config=recipe("pilot"),
            origin=1,
            extension=dict(ancestors=[dict(data=first, width=4096, windows=128)]),
        ),
    )
    for paths in ([], ["second"], ["second", "first"]):
        with pytest.raises(ValueError, match="ancestor"):
            ancestors(parent, dict(ancestors=paths), tmp_path)
    chain, previous = ancestors(parent, dict(ancestors=["first", "second"]), tmp_path)
    assert [a["data"] for a in chain] == [first, second]
    assert [a["positions"] for a in chain] == [524285, 524285]
    parent["run"]["extension"]["ancestors"][0]["positions"] = 524288
    with pytest.raises(ValueError, match="ancestor position"):
        ancestors(parent, dict(ancestors=["first", "second"]), tmp_path)
    key = field or "content"
    ledger(
        tmp_path / "new",
        [
            (
                "old" if key == "doc" else "new",
                "group" if key == "grp" else "new",
                "same" if key == "content" else "new",
                new_split,
                "",
                0,
            )
        ],
    )
    db = sqlite3.connect(
        (tmp_path / "new" / "ledger.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True
    )
    store = SimpleNamespace(width=16384, db=db)
    if field:
        with pytest.raises(ValueError, match="Cross-stage.*" + field):
            disjoint(store, 16384, previous)
    else:
        disjoint(store, 16384, previous)
    assert len(db.execute("PRAGMA database_list").fetchall()) == 1
    db.close()
