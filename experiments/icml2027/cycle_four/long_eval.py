"""Development-only stage scoring. Keep the two 16K panel identities separate."""

from confirmation_training.binding import bind
from data import check, read, save
from evaluation import development as dev
from evaluation.long_context import digest
from training import train

from . import layout

fresh = bind(train.evaluate_dev, development_api=layout.development_api)
ANCHOR = "canonical-8834.json"


def _checked(report, span):
    check(
        report["span"] == span and report["retrieve"] is True and report["world"] == 8,
        "wrong original development coverage",
    )
    replay = dev.aggregate([dict(report, world=1, rank=0)])
    check(
        all(replay[k] == report[k] for k in ("causal", "metrics", "domains")),
        "changed development aggregate",
    )
    return report


def references(out, stage):
    """The 8834 fresh score binds its same-checkpoint original-panel anchor."""
    check(1 <= stage < len(train.ENDS), "invalid long-context stage")
    boundary = read(out / "dev-8834.json")
    layout.cases(boundary)
    anchor = read(out / ANCHOR)
    check(
        boundary["promotion"] is True
        and boundary["retrieve"] is True
        and boundary["canonical_sha256"] == digest(anchor),
        "missing or changed original-panel reference",
    )
    refs = [_checked(anchor, 16384)]
    for i in range(1, stage):
        prior = read(out / f"dev-{train.ENDS[i]}.json")
        check(prior["promotion"] is True, "blocked previous stage")
        refs.append(_checked(prior, train.STEPS[train.ENDS[i] - 1][1]))
    return refs


def score(model, root, out, recipe, step, stage, n, last):
    """Drop-in training.train.score for the registered 10B schedule."""
    check(
        1 <= step <= len(train.STEPS)
        and (stage, n) == train.STEPS[step - 1][:2]
        and train.ENDS[0] == 8834
        and recipe.model == "research",
        "invalid development schedule",
    )
    cap = 16384 if n == 15936 else n
    boundary = step in train.ENDS
    evaluator = fresh if stage == 0 else train.evaluate_dev
    report = evaluator(model, root, recipe, cap, step == 128 or last or boundary)
    if not boundary:
        return report, train.consensus(True)

    if stage == 0:
        # The short-context regression check compares two *fresh* suffix inventories.
        allowed = layout.gate(report, read(out / "dev-128.json"))
        anchor = _checked(train.evaluate_dev(model, root, recipe, 16384, True), 16384)
        report["canonical_sha256"] = train.consensus(digest(anchor))
        if not train.dist.get_rank():
            save(out / ANCHOR, anchor)
    else:
        refs = references(out, stage)
        _checked(report, cap)
        allowed = all(dev.gate(report, ref) for ref in refs)
        # Agree before entering a conditional distributed evaluation.
        if stage in (1, 3) and train.consensus(bool(allowed)):
            extra = _checked(train.evaluate_dev(model, root, recipe, 131072, True), 131072)
            allowed = all(dev.gate(extra, ref) for ref in refs)
            if not train.dist.get_rank():
                save(out / f"gate-131072-{step}.json", extra)
    report["promotion"] = train.consensus(bool(allowed))
    return report, report["promotion"]
