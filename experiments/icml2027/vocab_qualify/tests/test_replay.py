"""A dry in-memory worker for the real fixed grid, using invented measurements."""

import json
import pytest
from vocab_qualify import protocol as p, runner, verify
from vocab_qualify.__main__ import main


class Fake:
    def __init__(self, fail=None):
        self.fail = fail
        self.measured = 0
        self.order = []

    def step(self, fn):
        rows = []
        for rank in range(8):
            self.rank = rank
            rows.append(fn())
        return rows

    def setup(self):
        pass

    def correctness(self, mode, case):
        if self.fail == "parity" and self.rank == 7:
            raise runner.Stopped("candidate_drift", [7])
        n = case[1] or p.rank_rows(self.rank)
        return dict(
            rank=self.rank,
            seed=p.seed(self.rank, n),
            counts=p.counts(case, self.rank),
            pointer=None if case[0] == "scores" else p.pointer_counts(n, self.rank),
            comparisons=4,
            bit_mismatches=0,
            nonfinite=0,
        )

    def allocate(self):
        pass

    def peak(self, mode, tile, keep):
        original = mode == "original"
        allocated = 13 if original else 12
        if self.fail == "memory" and self.rank == 5 and not original:
            allocated = 14
        return dict(
            calls=p.calls(p.rank_rows(self.rank), keep, original=original),
            allocated=allocated << 30,
            reserved=(allocated + 1) << 30,
            external=[1 << 30, 2 << 30],
        )

    def reference(self, tile, keep):
        pass

    def interval(self, mode, tile, keep):
        if self.fail == "timeout" and self.measured == 69:
            raise runner.Stopped("deadline", [5])
        self.measured += 1
        if self.rank == 0:
            self.order.append(mode)
        value = (100 + self.rank if mode == "original" else 80 - self.rank) * 10**6
        return [value, value - 1000000]


def fabricated(fail=None):
    manifest = "".join(f"{sha}  {k}\n" for k, sha in p.local().items())
    key = p.sha(manifest.encode())
    workers = [
        dict(
            rank=i,
            device="H100 synthetic",
            memory=80 << 30,
            cc=[9, 0],
            uuid=p.digest(i),
            node=p.digest("test"),
            torch="fake",
            cuda="fake",
            triton="fake",
            bf16_reduced=True,
            tf32=False,
        )
        for i in range(8)
    ]
    trace = dict(
        source=p.source("native", key, manifest),
        manifest=manifest,
        workers=workers,
        safety=[],
        memory=[],
        timing=[],
        elapsed_ns=315 * 10**9,
        failure=None,
    )
    session = Fake(fail)
    try:
        runner.suite(session, trace, "native")
    except runner.Stopped as error:
        trace["failure"] = error.report
    return trace, key, session


def test_entire_eight_rank_grid_independent_reconstruction(tmp_path):
    trace, pin, worker = fabricated()
    assert worker.measured == 8 * 12 * 120 * 2
    assert worker.order[:4] == ["original", "native", "native", "original"]
    assert sum(p.rank_rows(r) for r in range(8)) == 246997
    key = verify.publish(tmp_path, trace, "native", pin)
    result = verify.replay(tmp_path, expected=key, release_sha256=pin, mode="native")
    assert result["passed"] and result["verified"] and result["world"] == 8
    assert not result["training_authorized"] and not result["full_update_verified"]
    assert result["measured_cells"] == 12 and result["exact_cases_per_rank"] == 20
    for i, cell in enumerate(result["cells"]):
        assert cell["timing"]["speedup"] == 107 / 80 - 1
        assert cell["timing"]["paired_95_interval"] == [107 / 80 - 1] * 2
        assert cell["baseline"]["replayed_targets"] == [165077, 181461, 165077, 181461][i // 3]
        assert cell["candidate"]["replayed_targets"] == [165077, 181461, 91349, 124117][i // 3]
    with pytest.raises(ValueError):
        verify.replay(tmp_path, expected=p.digest(7), release_sha256=pin, mode="native")
    with pytest.raises(ValueError):
        verify.replay(tmp_path, expected=key, release_sha256=pin, mode="anchor")
    with pytest.raises(ValueError):
        verify.replay(tmp_path, expected=key, release_sha256=p.digest("other"), mode="native")
    trace["elapsed_ns"] += 1
    (tmp_path / "trace.json").write_bytes(p.encoded(trace))
    with pytest.raises(ValueError, match="record changed"):
        verify.replay(tmp_path, expected=key, release_sha256=pin, mode="native")


@pytest.mark.parametrize(
    "fail,reason",
    [("parity", "candidate_drift"), ("memory", "memory_regression"), ("timeout", "deadline")],
)
def test_early_exit_is_never_eligible(tmp_path, fail, reason):
    trace, pin, worker = fabricated(fail)
    if fail != "timeout":
        assert worker.measured == 0
    assert trace["failure"]["reason"] == reason and not trace["timing"]
    key = verify.publish(tmp_path, trace, "native", pin)
    result = verify.replay(tmp_path, expected=key, release_sha256=pin, mode="native")
    assert result["verified"] and not result["passed"]
    trace["failure"] = None
    with pytest.raises(ValueError):
        verify.assess(trace, "native", pin)


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x["workers"][3].update(uuid=x["workers"][4]["uuid"]),
        lambda x: x["workers"][7].update(device="H100 MIG"),
        lambda x: x["workers"][0].update(torch="alternate build"),
        lambda x: x["safety"][6]["records"][0].update(nonfinite=1),
        lambda x: x["safety"][9]["records"][1].update(bit_mismatches=1),
        lambda x: x["safety"][9]["records"][2].update(seed=0),
        lambda x: x["safety"][11]["records"][6].update(pointer=[0, 0, 0]),
        lambda x: x["memory"][2]["records"][5]["candidate"].update(calls=[0, 1]),
        lambda x: x["memory"][1]["records"][6]["baseline"].update(external=[1, 66 << 30]),
        lambda x: x["timing"][0]["pairs"][0].__setitem__(0, 1),
        lambda x: x["timing"][0]["pairs"].pop(),
        lambda x: x["timing"][0]["pairs"][6][1][7].__setitem__(1, 0),
        lambda x: x.update(elapsed_ns=1801 * 10**9),
        lambda x: x.update(elapsed_ns=1),
        lambda x: x.update(elapsed_ns=p.SOFT * 10**9),
        lambda x: x["memory"][1]["records"][0]["baseline"].update(
            allocated=70 << 30, reserved=70 << 30
        ),
        lambda x: x["timing"][0]["pairs"][20][1][0].__setitem__(1, x["elapsed_ns"] + 1),
        lambda x: x["timing"][0]["pairs"][20][1][0].__setitem__(3, x["elapsed_ns"] + 1),
        lambda x: x.update(manifest=x["manifest"] + "\n"),
    ],
)
def test_reject_inconsistent_aggregate_even_with_fresh_pin(change):
    trace, pin, _ = fabricated()
    change(trace)
    with pytest.raises(ValueError):
        verify.assess(trace, "native", pin)


def test_no_unsafe_cli_options(tmp_path):
    args = ["run", "--out", str(tmp_path), "--release-sha256", p.digest(0), "--mode", "native"]
    for option in ("--data", "--seed", "--rows", "--checkpoint", "--submit", "--minutes"):
        with pytest.raises(SystemExit):
            main(args + [option, "bad"])


def test_manifest_check_and_missing_pin(tmp_path, monkeypatch):
    manifest = "".join(f"{sha}  {name}\n" for name, sha in p.local().items())
    pin = p.sha(manifest.encode())
    assert p.source("anchor", pin, manifest, worker=True)["release_sha256"] == pin
    changed = manifest + manifest.splitlines(keepends=True)[0]
    with pytest.raises(ValueError):
        p.source("anchor", p.sha(changed.encode()), changed)
    changed = "0" * 64 + manifest[64:]
    with pytest.raises(ValueError, match="release file changed"):
        p.source("anchor", p.sha(changed.encode()), changed, worker=True)
    (tmp_path / "started.json").write_text("{}")
    with pytest.raises(ValueError, match="missing"):
        verify.replay(tmp_path, expected=pin, release_sha256=pin, mode="native")


def test_worker_joins_single_rank_failure_before_next_operation(monkeypatch):
    import time

    session = runner.Session.__new__(runner.Session)
    session.start = time.monotonic_ns()
    session.device = None
    session.total = 10000
    monkeypatch.setattr(runner.dist, "barrier", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "synchronize", lambda d: None)
    monkeypatch.setattr(runner.torch.cuda, "reset_peak_memory_stats", lambda d: None)
    monkeypatch.setattr(runner.torch.cuda, "max_memory_reserved", lambda d: 1000)
    monkeypatch.setattr(runner, "external", lambda d: 0)
    monkeypatch.setattr(runner, "gather", lambda item: [item] * 7 + [("native_drift", None)])
    with pytest.raises(runner.Stopped) as status:
        session.step(lambda: 23)
    assert status.value.report == {"reason": "native_drift", "ranks": [7]}
    monkeypatch.setattr(runner, "gather", lambda item: [item] * 8)
    monkeypatch.setattr(runner, "external", lambda d: 8680)
    with pytest.raises(runner.Stopped) as status:
        session.step(lambda: 23)
    assert status.value.report == {"reason": "board_limit", "ranks": list(range(8))}
    session.start -= p.SOFT * 10**9
    with pytest.raises(runner.Stopped) as status:
        session.step(lambda: pytest.fail("timed out operation must not run"))
    assert status.value.report["reason"] == "deadline"


def test_declared_passing_aggregate_cannot_override_failed_raw_evidence(tmp_path):
    trace, pin, _ = fabricated("parity")
    key = verify.publish(tmp_path, trace, "native", pin)
    file = tmp_path / "complete.json"
    document = json.loads(file.read_bytes())
    document["aggregate"]["passed"] = True
    file.write_bytes(p.encoded(document))
    with pytest.raises(ValueError, match="aggregate reconstruction"):
        verify.replay(
            tmp_path, expected=p.sha(file.read_bytes()), release_sha256=pin, mode="native"
        )


def test_memory_failure_requires_the_observed_ranks():
    trace, pin, _ = fabricated("memory")
    assert trace["failure"]["ranks"] == [5]
    trace["failure"]["ranks"] = [2]
    with pytest.raises(ValueError, match="unsafe measurement"):
        verify.assess(trace, "native", pin)


def test_check_imports_checks_late_kernel_origin(monkeypatch, tmp_path):
    from types import SimpleNamespace

    called = []

    def spec(name):
        called.append(name)
        if name == "vocab_probe.anchored":
            path = tmp_path / "anchored" / "__init__.py"
        elif name == "model":
            path = p.ROOT / "experiments/hl-block200/model.py"
        elif "." in name:
            pkg, unit = name.split(".", 1)
            path = p.ROOT / p.PREFIX / pkg / (unit + ".py")
        else:
            path = p.ROOT / p.PREFIX / name / "__init__.py"
        return SimpleNamespace(origin=str(path))

    monkeypatch.setattr(p.importlib.util, "find_spec", spec)
    with pytest.raises(ValueError, match="mixed release"):
        p.check_imports()
    assert "vocab_probe.anchored" in called
