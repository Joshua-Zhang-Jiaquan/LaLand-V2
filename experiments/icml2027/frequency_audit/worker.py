"""One paired development study with its own release and fresh output directory."""

from pathlib import Path
import sys
from data import check, sha
from confirmation_training.binding import bind
from guarded_neural import worker as parent
from . import scoring, analysis

ROOT = Path(__file__).resolve().parent
DESIGN = "cb21ac333239bb1b66f88855ab0b014197ea832dc043313be82b4f541ad0280a"
EARLIER = "b0569518a485cb37ae3257ebd09abd4fe5f68298fa67d99a6db09f57f5b441fc"
FILES = {"__init__.py", "worker.py", "analysis.py", "scoring.py"}


def identity():
    previous = parent.identity()
    check(
        parent.p.digest(previous) == EARLIER
        and sha(ROOT / "DESIGN.md") == DESIGN
        and {path.name for path in ROOT.glob("*.py")} == FILES,
        "unexpected previous or current release",
    )
    for name, module in tuple(sys.modules.items()):
        if (
            name.split(".")[0] == "frequency_audit"
            and "tests" not in name.split(".")
            and module is not None
        ):
            path = Path(module.__file__).resolve()
            check(path.parent == ROOT and path.name in FILES, "unexpected frequency module")
    return dict(
        previous,
        protocol="guarded-active-s17-comparison-v2",
        source_v1=EARLIER,
        design_v2=DESIGN,
        implementation_v2=parent.p.digest({name: sha(ROOT / name) for name in FILES}),
    )


def aligned(values, index, key, prior):
    parent.aligned(values, index, key, prior)
    specs = {}
    for n in parent.intervals.LENGTHS:
        docs = values[n]["results"]
        metrics = analysis.aggregate(docs)
        specs[n] = {"first_pair": metrics}
    if index == 0:
        analysis.diagnostic(specs)


cohort = bind(parent.cohort, scoring=scoring)
run = bind(parent.run, cohort=cohort, aligned=aligned, identity=identity)


def summarize(args, source):
    previous = parent.reference(args.parent, source)
    rows, _ = parent.p.open_packet(args.out, source, args.complete)
    for (i, key, _, old), row in zip(parent.inputs(args.data, previous), rows, strict=True):
        aligned(row, i, key, old)
    result = analysis.evaluate(rows)
    analysis.diagnostic(result["precision"])
    check(identity() == source, "different reviewer or parent release")
    value = dict(source=source, receipt=args.complete, results=result)
    print("aggregate", parent.fit.exclusive(args.aggregate, value), flush=True)


main = bind(parent.main, identity=identity, run=run, summarize=summarize)

if __name__ == "__main__":
    main()
