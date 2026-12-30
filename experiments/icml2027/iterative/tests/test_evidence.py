from copy import deepcopy
import pytest
import torch
from evaluation import decision
from evaluation.long_context import digest
from iterative import evidence as e
from iterative.model import preset, Model
from iterative import operator as op
from iterative import campaign as c
from iterative import train


def test_mechanisms():
    m = Model(preset("A4", "tiny", "span")).eval()
    ids = torch.randint(m.cfg.text_vocab, (1, 192))
    result = e.intervene(m, ids[:, :160], ids[:, 160:], torch.tensor([[[0, 2]]]), 42)
    assert set(result["interventions"]) == {
        "live",
        "no_memory",
        "no_feedback",
        "no_pointer",
        "forced",
    }
    assert result["bytes"]["archive"] > 0


def test_context():
    rows = []
    for d in decision.DOMAINS:
        controls = {key: digest([key, d]) for key in ("full", "short", "removed", "shuffled")}
        scores = {k: dict(nll=1 if k == "full" else 2) for k in controls}
        rows.append(
            dict(
                domain=d,
                source=controls["full"],
                suffix=digest(d),
                controls=controls,
                scores=scores,
            )
        )
    packet = {s: deepcopy(rows) for s in (42, 43, 44)}
    pin = digest([(r["domain"], r["source"], r["suffix"], r["controls"]) for r in rows])
    effect = e.context_effect(packet, pin)
    assert all(x["ci95"] == [0.5, 0.5] for x in effect.values())
    packet[44][2]["suffix"] = digest("bad")
    with pytest.raises(ValueError):
        e.context_effect(packet, pin)


def test_costs():
    records = {}
    for b in (1, 8):
        for n in (16384, 65536, 131072, 262144, 524288):
            item = dict(
                hardware=digest("node"),
                workload=digest((b, n)),
                batch=b,
                positions=n,
                prefill=n / 1000,
                seconds=n / 500,
            )
            records[f"{b}/{n}"] = dict(candidate=item.copy(), control=item)
    assert e.serving(records)["scaling_target"]
    records["8/524288"]["candidate"]["seconds"] *= 1.31
    assert not e.serving(records)["within_limit"]
    clocks = {
        str(s): {
            r: dict(decisions=list(range(100, 229)), records=list(range(101, 229)))
            for r in ("candidate", "control")
        }
        for s in (42, 43, 44)
    }
    assert e.confirmation_window(clocks, [0, 0.5, 1], 160)["target"]["timing_match"]
    clocks["44"]["candidate"]["decisions"] = [x + 10 for x in range(100, 229)]
    clocks["44"]["candidate"]["records"] = [x + 10 for x in range(101, 229)]
    with pytest.raises(ValueError):
        e.confirmation_window(clocks, [0, 0.5, 1], 165)


def test_a5_both_metrics(monkeypatch):
    monkeypatch.setattr(c.development, "_paired", lambda *_: None)
    monkeypatch.setattr(c, "cases", lambda x: x["cases"])

    def scores(nll, net):
        return dict(causal=nll, domains={d: dict(net=net) for d in decision.DOMAINS}, cases=42)

    assert c.improves(scores(1.0, 3), scores(2.0, 2))
    assert not c.improves(scores(1.0, 2), scores(2.0, 2))
    assert not c.improves(scores(2.0, 3), scores(2.0, 2))
    with pytest.raises(ValueError):
        c.improves(dict(scores(1.0, 3), cases=0), scores(2.0, 2))


def test_review_gate(tmp_path):
    opn = dict(
        shortlist=digest("shortlist"),
        exceptions={},
        inputs={str(i): digest(i) for i in range(8)},
        spec=dict(finalist_plan=c.SCORE_PLAN),
    )
    item = dict(consistent=True, max_abs_nll=0.0, count_delta={"english": {"net": 0}})
    packet = dict(
        operation=digest(opn),
        shortlist=opn["shortlist"],
        status="development_review_only",
        split="development",
        consistent=True,
        outcome={},
        receipt=digest("receipt"),
        bridge_sha256=digest("bridge"),
        worker_index_sha256=digest("index"),
        terminal={name: item for name in c.FINALISTS},
    )
    packet["evidence_sha256"] = digest(
        {k: v for k, v in packet.items() if k not in ("status", "outcome")}
    )
    layouts = [digest(42)]
    trial = dict(
        source=c.identity("research"),
        operation=opn,
        result=packet,
        result_sha256=digest(packet),
        layouts=layouts,
        extensions=[[]],
        cycle_plan=c.cycle_plan(layouts, [[]]),
    )
    train.preflight(c.Recipe(**c.design("A2", 120)), tmp_path, trial)
    with pytest.raises(FileNotFoundError):
        train.preflight(c.Recipe(**c.design("A2")), tmp_path, trial)
    with pytest.raises(FileNotFoundError):
        train.preflight(c.Recipe(**c.design("A5", 120)), tmp_path, trial)
    packet["consistent"] = False
    trial["result_sha256"] = digest(packet)
    with pytest.raises(ValueError):
        train.preflight(c.Recipe(**c.design("A2", 120)), tmp_path, trial)


def test_operations(tmp_path):
    for arm in c.ARMS:
        s = op.spec_for(c.design(arm, 120), 30)
        assert ("teacher" in s) == (arm in ("A6", "A7"))
        assert op.module(s) == "iterative.train"
    assert (
        op.command(["bash", "/test/ops/worker.sh", "arg"]) == "bash /test/iterative/worker.sh arg"
    )
    for i in range(4):
        spec = op.spec_for(c.design(f"A{i}", 2048), 120)
        path = tmp_path / "ledger" / spec["id"] / "001"
        path.mkdir(parents=True)
        op.ops.save(path / "spec.json", spec)
    with pytest.raises(ValueError):
        op.inventory(tmp_path, op.spec_for(c.design("A4", 2048), 120))
    op.inventory(tmp_path, op.spec_for(c.design("A4", 2048, cycle=2), 120))


def test_teacher_cost_and_admission(tmp_path):
    from iterative.review import bill, TEACHER

    side = (tmp_path / TEACHER).with_suffix(".json")
    side.parent.mkdir(parents=True)
    op.ops.save(side, dict(hours=0.5, sha256=c.TEACHER_DIGEST))
    for arm in c.ARMS:
        recipe = c.Recipe(**c.design(arm))
        assert bill(recipe, tmp_path, 2) == (2.5 if arm in ("A6", "A7") else 2)
    for arm, repair in (("A0", "slots"), ("A1", "split"), ("A0", "split")):
        with pytest.raises(ValueError):
            op.spec_for(c.design(arm, 120, repair), 30)


def test_reviewed_operator_and_worker_binding(tmp_path, monkeypatch):
    """Run the actual submission and worker code against an in-memory scheduler."""
    from ops import worker
    from confirmation_training.binding import bind

    private = tmp_path / "private"
    pilot = tmp_path / "pilot"
    for p in (
        pilot,
        private / "locks" / c.VERSION,
        private / "ledger",
        private / "results",
        tmp_path / "hl-next16",
    ):
        p.mkdir(parents=True)
    (private / "dispatch.lock").touch()
    (tmp_path / "hl-next16" / "hold").touch()
    commit = digest("revision")
    source = private / "release" / commit
    module = source / "experiments/icml2027/iterative/train.py"
    module.parent.mkdir(parents=True)
    module.touch()
    (source / "files.sha256").write_text(f"{op.ops.digest(module)}  {module.relative_to(source)}\n")
    cfg = c.design("A2", 120)
    rid = cfg["id"]
    ticket = dict(
        commit=commit,
        release=op.ops.digest(source / "files.sha256"),
        recipes={rid: digest(cfg)},
        minutes={rid: 30},
        attempts={rid: "001"},
    )
    review = digest(ticket)
    op.ops.save(private / "locks" / c.VERSION / (review + ".json"), ticket)
    op.ops.save(pilot / "request-003.json", {})
    op.ops.save(pilot / "receipt-003.json", dict(Result=dict(job_id="parent")))
    requests = []

    def query(action, arg):
        if action == "CreateJob":
            requests.append(op.ops.read(arg))
        return dict(job_id="mock", name="mock", status="job_queuing")

    from contextlib import nullcontext

    monkeypatch.setattr(op.admission, "installed", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(op, "capacity", lambda *_: dict(committed=0))
    monkeypatch.setattr(op, "preflight", lambda *_: None)
    monkeypatch.setattr(op.ops, "q", query)
    monkeypatch.setattr(op.ops, "git", lambda *_: commit)
    monkeypatch.setattr(op.ops, "check_inputs", lambda *_: {})
    for key in ("validate_template", "eligible", "verify"):
        monkeypatch.setattr(op.ops, key, lambda *_: None)
    assert not op.execute(private, pilot, review, cfg, 30)["dispatched"]
    assert not requests
    op.execute(private, pilot, review, cfg, 30, dispatch=True)
    assert len(requests) == 1 and "/iterative/worker.sh" in requests[0]["command"]
    work = private / "ledger" / rid / "001"
    launch = bind(worker.launch_arguments, REPO=source, train_module=op.module)
    args, minutes = launch(work, private, pilot, op.ops.digest(work / "manifest.json"))
    assert minutes == 30 and "iterative.train" in args
    assert op.ops.read(work / "manifest.json")["iterative_review"] == review
    with pytest.raises(ValueError):
        op.execute(private, pilot, review, cfg, 30, dispatch=True)
