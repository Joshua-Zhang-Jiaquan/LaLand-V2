"""Hardware, data and evaluation regressions without fitting or optimizer steps."""

import json
import random
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from laland.checkpoints import save_snapshot
from laland.config import recipe
from laland.data import MARK, checksum
from laland.evaluate import order_trial, score_order
from laland.model import VARIANTS
from laland.prepare import requirements
from laland.probe import live_target, require_probe, validate_probe
from laland.schedule import allocate
from laland.train import preflight, small_run


def test_short_qa_covers_every_fallback_before_start(tmp_path):
    c = dict(recipe(), sanity=False)
    t = c["training"]
    quotas = t["data"]["quota_tokens"]
    targets = requirements(t, 0.1)
    profile = {}
    for src, n in quotas.items():
        if src.startswith("qa_"):
            assert targets[src]["65536"] == targets[src]["all"] >= n * 1.1
        profile[src + ".train"] = dict(tokens=n, mass_above={k: 0 for k in targets[src]})
    for src in ("en_cc", "zh_cc"):
        for split in ("val", "test"):
            profile[f"{src}.{split}"] = dict(records=100)
    (tmp_path / "inventory.csv").write_text(
        "config_name,usable_tokens\n" + "".join(f"{s},{n}\n" for s, n in quotas.items())
    )
    corpus = SimpleNamespace(manifest=dict(fixture=False, profile=profile))
    src = "qa_megascience_longcot"
    assert targets[src]["65536"] == 989992060
    profile[src + ".train"]["tokens"] = 990000000
    for cap in (65536, 131072, 524288, 1048576):
        # The original default thresholds accepted only 800M short positions here.
        masses = profile[src + ".train"]["mass_above"]
        masses["65536"] = 190000000
        with pytest.raises(ValueError, match="intact .*65536"):
            preflight(c, corpus, tmp_path, cap)
        masses["65536"] = 990000000 - quotas[src]
        preflight(c, corpus, tmp_path, cap)


def probe_records(variant="full"):
    target = dict(
        nodes=1,
        gpus_per_node=2,
        workers=[
            dict(build={"revision": "abc", "source": "src"}, gpu=i, model="GPU", node=0)
            for i in range(2)
        ],
    )
    c = recipe()
    small_run(c, True, True)
    rows = []
    for row in list(allocate(c, 1048576, variant))[:4]:
        i = row["step"]
        active = set() if row["backbone_frozen"] else {"ar"}
        if i > 1 and variant != "baseline":
            active.add("block_ce")
            if variant not in ("sparse", "iterative"):
                active.add("velocity")
        replay = i == 4 and variant not in ("baseline", "no_history")
        if replay:
            active.add("router")
        rows.append(
            dict(
                **row,
                run_id="r",
                world=2,
                size="1b",
                variant=variant,
                manifest="id",
                resumed_from=1 if i == 2 else None,
                device="cuda",
                bf16=True,
                segment=16384,
                grad_norm=1.0,
                loss=dict.fromkeys(active, 1.0),
                counts=dict.fromkeys(active, 1),
                seconds=1.0,
                positions_per_second=1.0,
                cholesky_failures=0,
                peak_bytes=123,
                replayed_pages=int(replay),
                replay_positions=128 * int(replay),
                probe_target=deepcopy(target),
            )
        )
    return target, rows


@pytest.mark.parametrize("variant", VARIANTS)
def test_valid_probe_paths(variant):
    target, rows = probe_records(variant)
    validate_probe(rows, "id", 2, "1b", variant, target=target)


@pytest.mark.parametrize(
    "i,key,value",
    [
        (0, "device", "cpu"),
        (1, "resumed_from", None),
        (3, "replayed_pages", 0),
        (2, "grad_norm", float("nan")),
        (1, "seconds", 0),
        (2, "positions_per_second", float("nan")),
        (0, "probe_target", None),
        (1, "teacher_source", "off"),
        (2, "teacher_source", "same_scan"),
        (1, "loss", {"ar": 1.0}),
        (2, "counts", {"ar": 1}),
        (3, "stage", "B"),
    ],
)
def test_reject_incomplete_or_unstable_evidence(i, key, value):
    target, rows = probe_records()
    rows[i][key] = value
    with pytest.raises(ValueError):
        validate_probe(rows, "id", 2, "1b", "full", target=target)


def test_target_checks_every_rank_even_at_same_world_size():
    for field, value in [
        ("build", {"revision": "new", "source": "src"}),
        ("build", {"revision": "abc", "source": "modified"}),
        ("gpu", 123),
        ("model", "another GPU"),
        ("node", 1),
    ]:
        target, rows = probe_records()
        target["workers"][1][field] = value
        with pytest.raises(ValueError, match="probe_target"):
            validate_probe(rows, "id", 2, "1b", "full", target=target)


def test_live_target_native_hardware(monkeypatch):
    for name in ("LOCAL_WORLD_SIZE", "GROUP_RANK", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    props = SimpleNamespace(name="test", major=9, minor=0, total_memory=1024, uuid="GPU0")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda including_emulation: not including_emulation
    )
    target = live_target(torch.device("cuda", 0))
    assert target["nodes"] == target["gpus_per_node"] == 1
    assert target["workers"][0]["capability"] == [9, 0]
    assert len(target["workers"][0]["build"]["source"]) == 64
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: False)
    with pytest.raises(ValueError, match="BF16"):
        live_target(torch.device("cuda", 0))


def test_probe_requires_final_checkpoint(tmp_path):
    target, rows = probe_records()

    def verify():
        (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        require_probe(tmp_path, "id", "1b", "full", target)

    # Synthetic serialization only. No model is trained.
    payload = dict(
        step=4,
        run_id="r",
        world=2,
        variant="full",
        manifest="id",
        probe_target=target,
        config=dict(size="1b", sanity=True),
        model={"p": torch.ones(1)},
        teacher={"p": torch.ones(1)},
        optimizer={"state": {1: {}}},
    )
    path = save_snapshot(tmp_path, payload, True, 2)
    rows[-1]["snapshot_sha256"] = checksum(path)
    verify()
    payload["run_id"] = "another"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="changed"):
        verify()
    rows[-1]["snapshot_sha256"] = checksum(path)
    with pytest.raises(ValueError, match="recorded run"):
        verify()
    path.unlink()
    with pytest.raises(ValueError, match="Missing"):
        verify()


def test_order_pair_keeps_distractors_and_scores_both_queries():
    def get(src, split, index):
        assert src == "en_cc" and split == "val"
        return dict(ids=[MARK["doc"], *range(20 + 128 * index, 148 + 128 * index), MARK["eos"]])

    corpus = SimpleNamespace(manifest={"profile": {"en_cc.val": {"records": 4}}}, get=get)
    (body, reverse), queries, latest, fixed, (a, b, c) = order_trial(
        corpus, "en_cc", "val", 4096, 0, 0.35, random.Random(7)
    )
    assert len(body) + len(queries[0]) == len(reverse) + len(queries[1]) == 4096
    assert queries[0][1:-1] == body[a - 8 : a] == body[c - 8 : c]
    assert queries[1][1:-1] == body[b - 8 : b]
    assert body[b : b + 4] == fixed == reverse[b : b + 4]
    assert latest == (body[c : c + 4], reverse[c : c + 4])
    assert latest[0] != latest[1]
    copy = body.copy()
    copy[a : a + 4], copy[c : c + 4] = copy[c : c + 4], copy[a : a + 4]
    assert copy == reverse
    x, y = latest
    assert score_order([(x, fixed), (y, fixed)], latest, fixed)["joint_exact"] == 1
    stale = score_order([(x, fixed), (x, fixed)], latest, fixed)
    assert stale["joint_exact"] == stale["both_latest_exact"] == 0
    wrong = score_order([(x, x), (y, x)], latest, fixed)
    assert (
        wrong["unrelated_stable"] == 1
        and wrong["both_unrelated_exact"] == wrong["joint_exact"] == 0
    )


def test_packing_replays_only_changed_suffixes(tmp_path, monkeypatch):
    """Exercise the full planner with a counting sampler, without a 30B corpus."""
    from laland import audit
    from laland.packing import next_task
    from laland.release import identity, validate_packing

    corpus = SimpleNamespace(root=tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    visited = []

    class CountingSampler:
        def __init__(self, corpus, training, state=None):
            self.used = {s["id"]: s["quota_tokens"] for s in training["schedule"]}
            self.labels = {}
            self.linked = {}
            self.next = 1
            self.prefix = []
            if state:
                self.linked, self.next, self.prefix = state

        def state(self):
            return deepcopy((self.linked, self.next, self.prefix))

        def batch(self, row):
            visited.append(row["stage"])
            assert row["step"] == self.next
            self.next += 1
            for _ in range(row["linked_streams"]):
                task = next_task(self.linked, row["context"])
                self.linked[task] = self.linked.get(task, 0) + row["context"]
            if row["local_step"] == 1:
                self.prefix.append(row["stage"])
            if row["step"] == 45805:
                assert self.next == 45806 and self.prefix == list("ABCDE")

        def shortfalls(self):
            return {}

    monkeypatch.setattr(audit, "Sampler", CountingSampler)
    report = audit.replay_packing(corpus, recipe(), 1048576)
    assert len(visited) == 45805 + 2 * 805 + 305
    expected = identity(corpus, 1048576)
    validate_packing(report, expected)
    report["fallbacks"]["65536"]["linked"]["span"] -= 1
    with pytest.raises(ValueError, match="linked"):
        validate_packing(report, expected)
    del report["fallbacks"]["65536"]
    with pytest.raises(ValueError, match="fallback"):
        validate_packing(report, expected)


def test_packing_stops_when_coverage_becomes_unreachable(monkeypatch):
    from laland import audit
    from laland.packing import next_task
    from laland.release import requested_positions

    cap = 65536
    budget = requested_positions(cap)["math"] // 10
    skipped = []

    def pack_without_math(self, row):
        for _ in range(row["linked_streams"]):
            task = next_task(self.requested, row["context"])
            self.requested[task] += row["context"]
            self.linked["span" if task == "math" else task] += row["context"]
        if row["linked_streams"]:
            skipped.append(self.shortfalls().get("math", 0))

    monkeypatch.setattr(audit.Sampler, "batch", pack_without_math)
    with pytest.raises(ValueError, match="90%.*65536.*math"):
        audit.replay_packing(None, recipe(), cap)
    # A poor early mix is recoverable until the full schedule's allowance is spent.
    assert skipped[-2] <= budget < skipped[-1]


def test_restored_substitutions_count_against_the_selected_cap():
    from laland.packing import Sampler
    from laland.release import check_linked_coverage, requested_positions

    training = recipe()["training"]
    sampler = Sampler(None, training)
    # These substitutions fit the 1M schedule's allowance but exceed the 64K allowance.
    sampler.requested["update"] = 42 * 1048576
    sampler.linked["span"] = sampler.requested["update"]
    restored = Sampler(None, training, sampler.state())
    check_linked_coverage(1048576, requested_positions(1048576), restored.shortfalls())
    with pytest.raises(ValueError, match="90%.*65536.*update"):
        check_linked_coverage(65536, requested_positions(65536), restored.shortfalls())


def test_evaluator_reads_latest_without_changing_the_control(monkeypatch):
    from laland import evaluate
    from laland.model import Stream

    def get(src, split, index):
        return {"ids": [MARK["doc"], *range(20 + 128 * index, 148 + 128 * index), MARK["eos"]]}

    profile = {f"{s}.test": {"records": 4} for s in ("en_cc", "zh_cc")}
    corpus = SimpleNamespace(manifest={"profile": profile}, get=get)

    class Reader:
        def prefill(self, tokens, stream=None):
            stream = stream or Stream(cache=[], last=torch.empty((1, 0), dtype=torch.long))
            stream.last = torch.cat((stream.last, tokens), 1)
            return stream

        def generate(self, stream, length, steps):
            tokens = stream.last[0].tolist()
            query = tokens[-9:-1]
            assert length == 4 and tokens[-10] == MARK["latest"]
            body = tokens[:-10]
            pos = max(i for i in range(len(body)) if body[i : i + 8] == query)
            return torch.tensor([body[pos + 8 : pos + 12]])

    monkeypatch.setattr(evaluate, "ids", lambda m, x: torch.tensor([x]))
    report = evaluate.order_controls(Reader(), corpus, "test", 1024, 20, 4, 19)
    assert report["joint_exact"] == 1
    assert set(report["by_source"]) == {"en_cc", "zh_cc"}
    assert all(r["changed"] == r["unrelated_stable"] == 1 for r in report["trials"])


def test_multiple_workers_reject_mixed_builds_and_repeated_devices(monkeypatch):
    from laland import probe

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("GROUP_RANK", "0")
    props = SimpleNamespace(name="GPU", major=9, minor=0, total_memory=1024, uuid="GPU0")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 26, 1))
    monkeypatch.setattr(probe.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(probe.dist, "get_world_size", lambda: 2)

    changes = {"gpu": "different"}

    def gather(workers, local):
        workers[:] = [local, dict(local, local_rank=1, **changes)]

    monkeypatch.setattr(probe.dist, "all_gather_object", gather)
    device = torch.device("cuda", 0)
    assert live_target(device)["gpus_per_node"] == 2
    changes.clear()
    with pytest.raises(ValueError, match="same CUDA device"):
        live_target(device)
    changes["build"] = {"revision": "other"}
    with pytest.raises(ValueError, match="Inconsistent"):
        live_target(device)
