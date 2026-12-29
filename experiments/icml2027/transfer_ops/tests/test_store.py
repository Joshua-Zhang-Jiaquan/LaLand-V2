"""Check exact store bindings and fail-closed resolution without dispatch."""

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
from long_training import contract as c
from transfer_ops import store, protocol as p
from transfer_ops.campaign import Campaign
from transfer_training import receipts

d = c.digest


@pytest.fixture
def setup(tmp_path):
    private = tmp_path / "private"
    vault = private / "locks" / "transfer"
    vault.mkdir(mode=0o700, parents=True)
    base = tmp_path / "other"
    pilot = tmp_path / "pilot"
    src = tmp_path / "release"
    for path in (base, pilot, src):
        path.mkdir(mode=0o700)
    marker = dict(protocol=store.MARKER, store_id=d("synthetic volume"))
    file = base / store.FILENAME
    file.write_bytes(c.canonical(marker))
    file.chmod(0o600)
    links = dict(
        release=d("release"), allocation=d("allocation"), calibration_approval=d("profile")
    )
    metadata = dict(protocol=store.STORE, base=str(base), marker=d(marker), **links)

    def put(row):
        path = vault / (d(row) + ".json")
        if not path.exists():
            path.write_bytes(c.canonical(row))
            path.chmod(0o600)
        return d(row)

    def approval(row):
        a = dict(kind=p.PAIR, output_store=put(row), **links)
        return put(a), a

    pin, auth = approval(metadata)
    root = base / pin
    root.mkdir(mode=0o700)
    return SimpleNamespace(**locals())


def resolve(z, approval=None, auth=None, **kwargs):
    return store.pair_root(
        z.private,
        approval or z.pin,
        auth or z.auth,
        pilot=kwargs.get("pilot", z.pilot),
        src=kwargs.get("src", z.src),
    )


def test_unchanged_original_path_and_no_env_override(setup, monkeypatch):
    s = setup
    old = dict(s.auth)
    old.pop("output_store")
    monkeypatch.setenv("TRANSFER_ROOT", str(s.root))
    assert resolve(s, d(old), old) == s.private / "transfer" / "pairs" / d(old)
    assert not (s.private / "transfer").exists()
    monkeypatch.setenv("TRANSFER_ROOT", str(s.private))
    assert resolve(s) == s.root
    assert not list(s.root.iterdir())


@pytest.mark.parametrize(
    "key", ("release", "allocation", "calibration_approval", "marker", "protocol", "extra")
)
def test_substitute_record(setup, key):
    s = setup
    pin, a = s.approval({**s.metadata, key: d("wrong")})
    (s.base / pin).mkdir(mode=0o700)
    with pytest.raises(ValueError):
        resolve(s, pin, a)


@pytest.mark.parametrize("target", ("base", "root", "file"))
def test_fail_on_missing_public_or_redirected_location(setup, target):
    s = setup
    t = getattr(s, target)
    # Start with valid paths. A missing store may never redirect to the default.
    assert resolve(s) == s.root
    t.chmod(0o755 if t.is_dir() else 0o644)
    with pytest.raises(ValueError):
        resolve(s)
    t.chmod(0o700 if t.is_dir() else 0o600)
    elsewhere = t.with_name("moved")
    t.rename(elsewhere)
    with pytest.raises((ValueError, FileNotFoundError)):
        resolve(s)
    t.symlink_to(elsewhere)
    with pytest.raises(ValueError):
        resolve(s)
    assert not (s.private / "transfer").exists()


def test_reject_marker_hardlink_or_reencoding(setup):
    s = setup
    other = s.base / "copy"
    os.link(s.file, other)
    with pytest.raises(ValueError):
        resolve(s)
    other.unlink()
    s.file.write_bytes(c.canonical(s.marker) + b"\n")
    with pytest.raises(ValueError):
        resolve(s)


def test_output_store_is_production_only(setup):
    s = setup
    bad = dict(s.auth, kind=p.PROFILE)
    with pytest.raises(ValueError):
        resolve(s, d(bad), bad)
    with pytest.raises(ValueError):
        resolve(s, auth=dict(s.auth, output_store=d("no record")))


@pytest.mark.parametrize("name", ("pilot", "src"))
def test_require_protected_roots_and_no_overlap(setup, name):
    for value in (None, setup.base, setup.root, setup.tmp_path):
        with pytest.raises(ValueError):
            resolve(setup, **{name: value})


def test_final_review_reuses_approved_layout(setup, monkeypatch):
    s = setup
    roster = object()
    ctx = Campaign(s.private, s.src, {}, s.pin, s.auth, {}, None, s.pilot, roster, s.pilot)
    monkeypatch.setattr(
        receipts, "completed", lambda r, root, witness, expected: (r, root, witness, expected)
    )
    assert ctx.completed("w", expected="e") == (roster, s.root, "w", "e")
    with pytest.raises(ValueError):
        replace(ctx, roster=None).completed("w", expected="e")
    s.file.write_bytes(c.canonical(dict(s.marker, store_id=d("other"))))
    with pytest.raises(ValueError):
        ctx.completed("w", expected="e")
