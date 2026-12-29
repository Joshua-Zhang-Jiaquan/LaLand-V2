import json
import pytest
from benchmarks.verify import REGISTRY, audit, digest_files


def test_registry_is_not_a_launch_permit():
    reg = json.loads(REGISTRY.read_text())
    assert audit(reg) == dict(suites=20, datasets=19, scorer_files=8, exports=0)
    reg["suites"][-1]["mode"] = "generate"
    with pytest.raises(ValueError):
        audit(reg)


@pytest.mark.parametrize(
    "patch", [dict(template_sha256="0" * 64), dict(scorer_sha256="main"), dict(export_sha256="x")]
)
def test_invalid(patch):
    reg = json.loads(REGISTRY.read_text())
    reg["suites"][0].update(patch)
    with pytest.raises(ValueError):
        audit(reg)


def test_missing_code(tmp_path):
    with pytest.raises(ValueError):
        digest_files(json.loads(REGISTRY.read_text()), tmp_path)
