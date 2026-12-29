from copy import deepcopy
import pytest

from confirmation import selection as p


def bundle():
    h = p.digest
    names = ("plain", "repeated", "faster", "tie")
    screens = {
        n: dict(
            seed=42,
            release=h("release"),
            variant=h(n),
            status="complete",
            step=512,
            positions=268435456,
            checkpoint=h(["screen", n]),
            rounds=1 if i % 2 == 0 else 2,
            teacher=None,
            qualified=True,
        )
        for i, n in enumerate(names)
    }
    screens["failed"] = dict(seed=42, release=h("release"), variant=h("failed"), status="failed")
    lock = dict(
        protocol=p.VERSION,
        seed=42,
        screens=screens,
        finalists=list(names),
        tolerance=0.02,
        target_hours=10.0,
        order=h("order"),
        inventory=h("inventory"),
        panel=h("panel"),
        serving_workload=h("workload"),
    )
    results = {}
    for i, k in enumerate(names):
        a = screens[k]
        common = dict(
            split="development",
            oracle=False,
            panel=lock["panel"],
            serving_workload=lock["serving_workload"],
            teacher_hours=0.0,
            nll=dict.fromkeys(p.decision.DOMAINS, 2.0),
            net=dict.fromkeys(p.decision.LANGUAGES, 1 if i == 0 else 3),
            seconds_per_token=1.0 + i,
        )
        results[k] = dict(
            seed=42,
            release=a["release"],
            variant=a["variant"],
            from_checkpoint=a["checkpoint"],
            inventory=lock["inventory"],
            order=lock["order"],
            status="complete",
            positions=dict(
                common, step=2048, positions=1073741824, hours=11.0, checkpoint=h([k, 2048])
            ),
            gpu_hours=dict(
                common, step=2000, positions=1048576000, hours=10.0, checkpoint=h([k, 2000])
            ),
        )
    return dict(shortlist=lock, results=results)


def score(packet):
    return p.score(packet, expected_sha256=p.digest(packet["shortlist"]))


def test_rank_by_loss_then_net_then_latency():
    sample = bundle()
    result = score(sample)
    assert result["screen_failures"] == ["failed"]
    assert result["selected"] == dict(candidate=p.digest("repeated"), control=p.digest("faster"))
    sample["results"]["plain"]["gpu_hours"]["nll"]["math"] = 1.0
    assert score(sample)["selected"]["control"] == p.digest("plain")
    sample["results"]["tie"]["gpu_hours"]["seconds_per_token"] = 2.0
    assert score(sample)["selected"]["candidate"] is None
    sample["results"]["tie"]["status"] = "failed"
    assert score(sample)["finalist_failures"] == ["tie"]


def test_limits_lineage_and_exposure():
    base = bundle()
    bad = deepcopy(base)
    bad["shortlist"]["finalists"].append("failed")
    with pytest.raises(ValueError, match="campaign"):
        score(bad)
    bad = deepcopy(base)
    for i in range(34):
        bad["shortlist"]["screens"][str(i)] = dict(
            bad["shortlist"]["screens"]["failed"], variant=p.digest(i)
        )
    with pytest.raises(ValueError, match="campaign"):
        score(bad)
    bad = deepcopy(base)
    bad["results"]["plain"]["release"] = p.digest("wrong")
    with pytest.raises(ValueError, match="lineage"):
        score(bad)
    base["results"]["plain"]["gpu_hours"]["hours"] = 10.3
    assert not score(base)["matched_hours"]
    base["shortlist"]["screens"]["plain"]["teacher"] = p.digest("teacher")
    with pytest.raises(ValueError, match="teacher"):
        score(base)


def test_all_arms_overshoot_and_duplicate_checkpoint():
    sample = bundle()
    for r in sample["results"].values():
        r["gpu_hours"]["hours"] = 10.5
    summary = score(sample)
    assert not summary["matched_hours"] and summary["relative_difference"] == 0
    assert summary["max_relative_overshoot"] == pytest.approx(0.05)
    assert all(v is None for v in summary["selected"].values())
    sample["results"]["faster"]["gpu_hours"]["checkpoint"] = sample["results"]["plain"][
        "gpu_hours"
    ]["checkpoint"]
    with pytest.raises(ValueError, match="checkpoint"):
        score(sample)
