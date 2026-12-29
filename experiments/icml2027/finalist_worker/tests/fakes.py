"""Synthetic receipts, timing records and an in-process eight-rank rendezvous."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

from evaluation.long_context import digest
from evaluation.tests.test_development import shard
from finalist_dev.tests.fakes import manifest, serving_record
from finalist_worker import contract as c, run


def checkpoints(root, records):
    paths = []
    pins = []
    for arm, step in records:
        path = root / f"{arm}-{step}.pt"
        path.write_bytes(c.encode([arm, step, "synthetic"]))
        h = c.sha(path)
        ctrl = arm.startswith("ar")
        recipe = dict(
            id=arm,
            model="controls" if ctrl else "research",
            architecture=dict(size="200m", decoder="ar" if ctrl else "diffusion"),
        )
        if ctrl:
            recipe["architecture"]["family"] = "linear"
        side = dict(
            recipe=recipe,
            sha256=h,
            seed=42,
            step=step,
            tokens=step * 524288,
            hours=step / 100.0,
            release_sha256=digest("release"),
            config=recipe["architecture"],
            source=digest(arm),
        )
        path.with_suffix(".json").write_bytes(c.encode(side))
        paths.append(path)
        pins.append(h)
    return paths, pins


def setup(
    tmp_path, monkeypatch, records=(("loop", 994), ("loop", 2048), ("ar", 2048), ("ar", 2048))
):
    root = tmp_path / "fake"
    root.mkdir()
    paths, pins = checkpoints(root, records)
    code = c.code()
    proof = manifest()
    monkeypatch.setattr(c, "code", lambda: code)
    monkeypatch.setattr(c.development, "source_id", lambda: code["observer"])
    monkeypatch.setattr(c.profiler, "source_id", lambda: code["profiler"])
    monkeypatch.setattr(c.evaluate, "panel", lambda root: "fixed mock")
    monkeypatch.setattr(c.profiler, "workload", lambda p: proof if p == "fixed mock" else {})
    monkeypatch.setattr(
        c.frozen, "_validate_research", lambda meta, root: SimpleNamespace(**meta["recipe"])
    )
    original = c.sha
    monkeypatch.setattr(
        c, "sha", lambda p: c.TOKENIZER if p.name == "tokenizer.json" else original(p)
    )
    return SimpleNamespace(
        paths=paths,
        pins=pins,
        root=root,
        workload=digest(proof),
        manifest=proof,
        plan_path=tmp_path / "approval" / "plan.json",
        out=tmp_path / "result",
        code=code,
    )


def plan(x):
    x.expected = c.prepare(x.paths, x.pins, x.root, x.workload, x.plan_path.parent)
    x.plan = c.load_plan(x.plan_path, x.expected)
    return x


def parts(arm, rank):
    ctrl = arm.startswith("ar")
    s = shard(decoder="ar" if ctrl else "diffusion")
    s.update(world=8, rank=rank)
    s["rows"] = [r for r in s["rows"] if (r["id"] // 2) % 8 == rank]
    s["trials"] = [r for r in s["trials"] if r["id"] % 8 == rank]
    for row in s["rows"]:
        row["source"] = digest(["language", row["domain"], row["id"]])
        row["suffix"] = digest([row["source"], "suffix"])
    for trial in s["trials"]:
        trial["source"] = digest(["probe", trial["domain"], trial["id"]])
        trial["gap"] = 16384 - 52 - 128 * int((0.5 + trial["id"] % 10) / 10 * 125)
        if ctrl:
            trial.update(dict.fromkeys(("region_hit", "candidate_hit", "shortlist_hit", "hit")))
    if ctrl:
        s.update(family="linear", region_metric="unavailable")
    return s


class LocalWorker:
    def __init__(self, rank, group):
        self.rank = self.device = rank
        self.group = group
        self.hardware = dict(
            device="H100 synthetic", gpus=1, precision="bf16", torch="mock", cuda="mock"
        )

    def sync(self):
        pass

    def clean(self):
        pass

    def wait(self):
        self.group.barrier.wait()

    def gather(self, r):
        self.group.slots[self.rank] = r
        self.wait()
        return list(self.group.slots) if self.rank == 0 else None


def execute(x, monkeypatch):
    group = SimpleNamespace(
        barrier=Barrier(8, timeout=30.0), slots=[None] * 8, loads=[], profiles=[]
    )

    def load(path, root, device, rank):
        i = x.paths.index(path)
        entry = x.plan["items"][i]
        ident = {
            k: entry[k]
            for k in ("arm", "model", "positions", "step", "seed", "copy_dim", "source", "sha256")
        }
        ident.update(evaluator=x.code["loader"], parameters=200_000_000)
        group.loads.append((rank, i))
        return SimpleNamespace(rank=rank, arm=ident["arm"]), ident

    def partial(model, root, rank, *, checkpoint):
        assert model.rank == rank
        return dict(checkpoint=checkpoint, observer=x.code["observer"], part=parts(model.arm, rank))

    def timed(model, panel, *, checkpoint, expected_workload):
        assert model.rank == 0 and panel == "fixed mock" and x.workload == expected_workload
        assert all(w["shard"]["checkpoint"] == checkpoint for w in group.slots)
        group.profiles.append(checkpoint)
        result = serving_record(checkpoint, x.manifest, scale=1e-9)
        for cell in result["cells"]:
            cell.update(
                peak_allocated_bytes=100,
                peak_reserved_bytes=150,
                process_peak_rss_bytes=1000,
                meter=None,
            )
        return result

    monkeypatch.setattr(run.score_checkpoint, "load", load)
    monkeypatch.setattr(run.development, "shard", partial)
    monkeypatch.setattr(run.profiler, "measure", timed)

    def launch(rank):
        try:
            return run.execute(
                LocalWorker(rank, group),
                root=x.root,
                paths=x.paths,
                plan_path=x.plan_path,
                expected=x.expected,
                out=x.out,
            )
        except BaseException:
            group.barrier.abort()
            raise

    with ThreadPoolExecutor(max_workers=8) as threads:
        futures = [threads.submit(launch, rank) for rank in range(8)]
        x.receipt = futures[0].result()
        assert all(f.result() is None for f in futures[1:])
    assert group.profiles == [x.pins[i] for i in c.indices(x.plan)]
    assert Counter(group.loads) == Counter(
        (rank, i) for rank in range(8) for i in c.indices(x.plan)
    )
    return x
