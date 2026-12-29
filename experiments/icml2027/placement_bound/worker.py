"""Count distinguishable placements on the verified training replay, without prediction."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

from chain_transfer import selector
from copy_calibration import fit
from position_control import review, views
from signature_gate import packets
from . import rules, totals
from .rules import need

HERE = Path(__file__).resolve().parent
EVIDENCE = review.HERE / "evidence.json"
PRIOR = "8bf7bc1f57c2862c09eb8f7116482448aa9bbdec65cca4a1dccb8406f7a9c973"
DESIGN = "db33bca577b912b74c954e94aeb33d5dd9025f13ca2b4a8b1fb80b07bc3e4353"


def identity():
    need(
        __debug__
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not fit.torch.cuda.is_initialized()
        and fit.torch.get_num_threads() == 1,
        "CPU training-only inventory",
    )
    need(
        review.EVIDENCE == PRIOR == fit.sha(EVIDENCE) and fit.sha(HERE / "DESIGN.md") == DESIGN,
        "changed commitments",
    )
    review.verify()
    old = json.loads(EVIDENCE.read_bytes())
    previous = fit.digest(packets.identity(fit))
    need(previous == old["source"]["previous"], "changed training dependencies")
    files = {k: fit.sha(HERE / k) for k in ("__init__.py", "rules.py", "totals.py", "worker.py")}
    return dict(
        protocol="placement-classes-v1",
        device="cpu",
        training_only=True,
        exploratory=True,
        eligible_for_nomination=False,
        split="training",
        implementation=fit.digest(files),
        design=DESIGN,
        placement=PRIOR,
        placement_review=fit.sha(review.HERE / "review.py"),
        selector=fit.audit.ARTIFACT,
        previous=previous,
    )


def run(root, artifact):
    scope = json.loads(EVIDENCE.read_bytes())["results"]
    prior = json.loads(review.PRIOR.read_bytes())
    need(packets.audit(root, fit, frozen=True) == prior["inventory"], "training inventory")
    need(
        artifact.resolve() == artifact
        and artifact.is_file()
        and fit.sha(artifact) == fit.audit.ARTIFACT,
        "expected protected selector",
    )
    coef = fit.torch.from_numpy(fit.audit.read_weights(artifact))
    two = totals.Table(2)
    four = totals.Table(4)
    seen, labels = 0, 0
    for records in packets.linked(root, "out", fit):
        items = [r[0]["protected"] for r in records]
        data, starts = views.batches(items)
        use = selector.apply(fit.mix.collect(items), coef)[1]
        for current in data:
            need(
                fit.torch.equal(use, selector.apply(fit.mix.collect(current), coef)[1]),
                "support changed",
            )
        decisions = use.tolist()
        for i, (_, gold, task, first, _) in enumerate(records):
            need(first == (seen % 16 == 0) and task in totals.TASKS, "query order")
            query = items[i][0]
            candidates = [r[i][1] for r in data[:4]]
            size = views.eligible(query, candidates, gold, decisions[i], starts[i])
            if size:
                inputs = [a.tolist() for a in candidates[:size]]
                for table in [two, four] if size == 4 else [two]:
                    patterns = rules.classify(
                        query.tolist(), inputs[: table.size], int(gold[0]), decisions[i]
                    )
                    table.add(seen // 16, task, bool(first), patterns)
            seen += 1
            labels += int((gold >= 0).sum())
        if seen % 4096 == 0:
            print("classified", seen, flush=True)
    need(
        seen == scope["questions"]
        and labels == scope["labels"]
        and fit.sha(artifact) == fit.audit.ARTIFACT,
        "different cases",
    )
    return dict(two=two.report(scope["groups"]["two"]), four=four.report(scope["groups"]["four"]))


def main():
    os.umask(0o077)
    arg = ArgumentParser(allow_abbrev=False)
    arg.add_argument("--identity", action="store_true")
    arg.add_argument("--expected")
    for name in ("data", "selector", "out"):
        arg.add_argument("--" + name, type=Path)
    args = arg.parse_args()
    current = identity()
    if args.identity:
        print(fit.digest(current))
        return
    need(
        args.expected == fit.digest(current)
        and all(p is not None and p.is_absolute() for p in (args.data, args.selector, args.out)),
        "source digest and absolute paths",
    )
    root = fit.source._root(args.data)
    out = args.out
    need(
        out.resolve() == out
        and not out.exists()
        and not out.is_symlink()
        and not out.is_relative_to(root)
        and not out.is_relative_to(packets.ROOT)
        and out.parent.is_dir()
        and not out.parent.stat().st_mode & 0o077
        and out.parent.stat().st_uid == os.geteuid(),
        "use a new external private result path",
    )
    with fit.torch.inference_mode(), fit.torch.autocast("cpu", enabled=False):
        results = run(root, args.selector)
    need(identity() == current, "source drift")
    print("aggregate", fit.exclusive(out, dict(source=current, results=results)), flush=True)


if __name__ == "__main__":
    main()
