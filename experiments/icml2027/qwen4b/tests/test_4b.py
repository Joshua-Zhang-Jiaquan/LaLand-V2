import math
import pytest
import torch

from qwen4b import manifest, PRIMARY, BASE, snapshot
from qwen4b import comparison as c, diagnostic as d


def test_pins():
    a, b = map(manifest, (PRIMARY, BASE))
    assert a["revision"] != b["revision"] and a["shards"] != b["shards"]
    assert a["metadata"]["tokenizer.json"]["sha256"] == snapshot.NEX
    assert b["metadata"]["tokenizer.json"]["sha256"] == snapshot.REFERENCE
    with pytest.raises(ValueError):
        manifest("unregistered")


def test_size_and_reference(monkeypatch):
    ref = dict(model=PRIMARY, revision=manifest(PRIMARY)["revision"], checkpoint=c.digest("ref"))
    monkeypatch.setattr(c, "verify_snapshot", lambda root: ref)
    lock = dict(
        version="qwen4b-v1",
        qwen=ref,
        candidate=c.digest("small"),
        candidate_tokenizer=snapshot.NEX,
        hierarchy=False,
        candidate_parameters=1_000_000_001,
        qwen_parameters=c.TEXT_PARAMETERS,
    )

    def verify():
        c.preflight(lock, registered=c.digest(lock), folder=None)

    with pytest.raises(ValueError, match="smaller"):
        verify()
    lock.update(hierarchy=True, candidate_parameters=2_000_000_001)
    with pytest.raises(ValueError, match="smaller"):
        verify()
    lock.update(candidate_parameters=2_000_000_000, source=c.SOURCE_SHA256, panels={})
    with pytest.raises(ValueError, match="incomplete"):
        verify()
    lock.update(qwen=dict(ref, model=BASE))
    with pytest.raises(ValueError, match="identity"):
        verify()


def test_strict_suffix_shift():
    class Next:
        embed_tokens = torch.nn.Embedding.from_pretrained(torch.eye(3))

        def __call__(self, input_ids, use_cache):
            assert not use_cache
            return type("Output", (), {"last_hidden_state": self.embed_tokens((input_ids + 1) % 3)})

    assert abs(d.loss(Next(), [i % 3 for i in range(d.WIDTH)]) - math.log(1 + 2 / math.e)) < 1e-6
