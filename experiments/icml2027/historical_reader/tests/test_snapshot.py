from hashlib import sha256
import json
import shutil

import pytest
from historical_reader import HERE, ROOT, ORIGINAL, REGISTERED, snapshot, checked


def test_analysis_inventory_and_canonical_review_are_unchanged(tmp_path):
    source = tmp_path / "cycle_four"
    source.mkdir()
    for f in (ROOT / "cycle_four").iterdir():
        if f.suffix in (".py", ".sh"):
            shutil.copyfile(f, source / f.name)
    (source / "review.py").write_text("raise RuntimeError('host code')\n")
    with snapshot(source) as root:
        original = root / "cycle_four"
        manifest = json.loads(checked(HERE / "files.json", REGISTERED))
        assert {
            p.name: sha256(p.read_bytes()).hexdigest() for p in original.iterdir()
        } == manifest
        assert sha256((original / "review.py").read_bytes()).hexdigest() == ORIGINAL
        assert (source / "review.py").read_text().startswith("raise RuntimeError")
    assert not root.exists()
    (source / "reader.py").write_text("pass\n")
    with pytest.raises(ValueError, match="unverified"):
        with snapshot(source):
            pass


def test_an_extra_reader_module_or_a_redirect_refuses_replay(tmp_path):
    source = tmp_path / "cycle_four"
    source.mkdir()
    for f in (ROOT / "cycle_four").iterdir():
        if f.suffix in (".py", ".sh"):
            shutil.copyfile(f, source / f.name)
    (source / "fake.py").touch()
    with pytest.raises(ValueError, match="inventory"):
        with snapshot(source):
            pass
    (source / "fake.py").unlink()
    (source / "reader.py").unlink()
    (source / "reader.py").symlink_to(ROOT / "cycle_four" / "reader.py")
    with pytest.raises(ValueError, match="ordinary"):
        with snapshot(source):
            pass


def test_two_historical_fit_and_reader_bindings_reproduce_offline():
    from historical_reader import launch

    pin = "89c6dce8ea1392057f4ab52c6b0d72e3bc2fe9ececb18d8c837ba7cff6643655"
    run = launch(
        [
            "-c",
            "import stable_transfer as model\n"
            f"decision, fits=model.authorize('{pin}')\n"
            "assert len(fits)==2\nprint('verified')",
        ],
        capture=True,
    )
    assert run.stdout.strip() == "verified"
