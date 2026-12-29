"""CPU-only fixture shared with subsequent, separately authorized stage tests."""

from types import SimpleNamespace

from confirmation.tests.test_stages import report as native
from data import sha
from evaluation import controls, linked
from evaluation.tests.test_linked import mock_parts
from long_training import contract as c, worker
from long_training.tests import test_resume as tiny
from training import store, train
from .. import contract as t, verify


def development(width, fail=None, *, unrouted=False):
    """Exactly one invented native development receipt. No model or corpus involved."""
    assert width in (16384, 65536, 131072, 262144)
    r = native(width, fail=fail, unrouted=unrouted)
    r.pop("promotion")
    if not unrouted:
        r["region_metric"] = "shortlist_induced_top4"
    parts = mock_parts()
    docs = [d for pair in zip(parts[0]["records"], parts[1]["records"], strict=True) for d in pair]
    for d in docs:
        for a in d["answers"]:
            a.pop("oracle")
            a.pop("wrong")
            if unrouted:
                a.update(selected=None, shortlist=None, region=None, stale_page=None)
                a["learned"].pop("masked_nll")
    opts = dict(family="linear") if unrouted else {}
    api = controls if unrouted else linked
    r["linked"] = api.linked_aggregate(
        [
            dict(
                parts[0],
                decoder=r["decoder"],
                region_metric=r["region_metric"],
                world=8,
                rank=i,
                oracle=False,
                records=docs[i::8],
                **opts,
            )
            for i in range(8)
        ]
    )
    return r


def measurement(ctx):
    # Simulated device labels exercise the receipt format, with no real device calls.
    return dict(
        plan_sha256=c.digest(ctx.plan),
        world=8,
        precision="bf16",
        backend="nccl",
        device="synthetic H100",
        seconds=90.0,
        memory=dict(
            allocated_gib=24.0,
            reserved_gib=27.0,
            board_gib=28.0,
            peak_board_fraction=0.35,
            mean_board_fraction=0.3,
            mean_gpu_busy=None,
        ),
    )


def patch(monkeypatch):
    parts = mock_parts()
    docs = [d for pair in zip(parts[0]["records"], parts[1]["records"], strict=True) for d in pair]
    monkeypatch.setattr(linked, "BINDINGS", linked._commitment(docs))
    monkeypatch.setattr(tiny, "make_dev", lambda width, retrieve=True: development(width))
    monkeypatch.setattr(tiny.Recipe, "build", lambda recipe: tiny.Mini())
    original = train.optimizer
    monkeypatch.setattr(train, "optimizer", lambda m, fused: original(m, False))
    monkeypatch.setattr(worker, "DDP", lambda m, **kwargs: m)
    monkeypatch.setattr(worker.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(worker.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(worker.dist, "broadcast_object_list", lambda packet, src: None)
    monkeypatch.setattr(worker.dist, "barrier", lambda: None)
    monkeypatch.setattr(worker.dist, "all_reduce", lambda x, op: None)
    monkeypatch.setattr(train, "consensus", lambda x: x)
    monkeypatch.setattr(train, "gather", lambda x: [x] * 8)
    monkeypatch.setattr(train, "update", tiny.tiny_update)
    monkeypatch.setattr(
        worker, "Bundle", lambda path: SimpleNamespace(x=SimpleNamespace(shape=(2048, 65536)))
    )
    monkeypatch.setattr(worker.config, "archive_digest", lambda: "b" * 64)
    monkeypatch.setattr(train, "evaluate_dev", lambda m, r, recipe, n, retrieve: development(n))
    monkeypatch.delenv("STOP_EPOCH", raising=False)


def make(tmp_path, monkeypatch):
    """Exercise the real 65K worker on a miniature model and generated scalar updates."""
    patch(monkeypatch)
    parent, data, child, out = (
        tmp_path / name for name in ("parent", "invented", "child", "measurement")
    )
    child.mkdir()
    out.mkdir()
    manifests = tiny.parent_files(parent, data)
    monkeypatch.setattr(worker.config, "releases", lambda root: manifests)
    training = c.parent_plan(parent, sha(parent / "step-008834.pt"), {"mode": "stream"})

    def advance(until, approval=None):
        previous, cursor = worker.admission(child, parent, training, until, approval)
        charge = store.Charge(child, c.WORLD)
        status = worker.execute(
            tiny.RECIPE,
            training,
            parent,
            data,
            child,
            until,
            approval,
            None,
            tiny.CPU,
            charge,
            previous,
            cursor,
        )
        charge.record(until, "exit")
        store.mark(child, status)

    advance(c.PROFILE)
    approval = sha(child / "qualification-65536.json")
    advance(c.LAST, approval)
    checkpoint = sha(child / t.CHECKPOINT)
    pins = dict(
        continuation_sha256=c.digest(training),
        qualification_sha256=approval,
        checkpoint_sha256=checkpoint,
        dev_sha256=sha(child / t.BOUNDARY),
    )
    ctx = t.inspect(parent, child, **pins)
    raw = development(t.WIDTH)
    stamp = verify.publish(out, ctx, raw, measurement(ctx))
    return SimpleNamespace(
        parent=parent,
        child=child,
        out=out,
        data=data,
        checkpoint=checkpoint,
        pins=pins,
        stamp=stamp,
        report=raw,
        plan=ctx.plan,
        ctx=ctx,
        training=training,
    )
