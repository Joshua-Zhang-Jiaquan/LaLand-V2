"""One offline development analysis of two fixed copy policies. No neural execution."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import torch

from chain_dev import language, mix
from copy_calibration import fit, review
from data import check, sha
from shared_dev import audit, protocol as p, summary
from signature_gate import core, packets, trial

from . import decisions, generation, independent

HERE = Path(__file__).resolve().parent
SCREENS = packets.ROOT / "results/icml2027/screens"
DESIGN = "dd805aef34dd728f09a724d4e8ffd36e4117abd54e99624bc63755a871d11d44"
PRIOR = "2edc5a4d59dcfa3e79c4f9da8cf9c77dd6d7db6235d56f22238ca1baf2aad47e"
GENERATION = "c0b200d264ef302eb4fe0ecbd498e6c467655c418eb33d6d13123449dfc1d30c"
FILES = ("__init__.py", "worker.py", "generation.py", "decisions.py", "independent.py")


def identity(kind, pin):
    check(
        __debug__
        and kind in p.KINDS
        and sha(HERE / "DESIGN.md") == DESIGN
        and (kind != "generation" or pin == GENERATION)
        and language.DRAWS == 10000
        and language.SEED == 20261229
        and core.RULES == ("affine", "lookup")
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1,
        "wrong experiment or CPU environment",
    )
    prior = review.pinned(SCREENS / "signature-gate.json", PRIOR)
    paired = review.pinned(SCREENS / ("shared-" + kind + ".json"), pin)
    check(
        prior["source"] == packets.identity(fit)
        and paired["family"] == kind
        and paired["device"] == "cpu"
        and paired["protocol"] == p.VERSION
        and paired["split"] == "development"
        and paired["scheduled_training"] is False
        and paired["exploratory"] is True
        and paired["draws"] == language.DRAWS
        and paired["bootstrap_seed"] == language.SEED
        and set(paired["runs"]) == set(p.ROUTES),
        "unregistered parent",
    )
    for key, m in tuple(sys.modules.items()):
        if key.split(".")[0] == "signature_dev" and m is not None and "tests" not in key.split("."):
            path = Path(m.__file__).resolve()
            check(path.parent == HERE and path.name in FILES, "mixed source")
    source = dict(
        protocol="lookup-offline-paired-v1",
        split="development",
        exploratory=True,
        eligible_for_nomination=False,
        scheduled_training=False,
        family=kind,
        implementation=p.digest({f: sha(HERE / f) for f in FILES}),
        design=DESIGN,
        shared_review=review.reviewer(),
        paired_sha256=pin,
        training_sha256=PRIOR,
        selector=fit.audit.ARTIFACT,
        gate=prior["private_fit_sha256"],
        seed=language.SEED,
        draws=language.DRAWS,
    )
    return source, paired, prior


def read_data(root, kind, paired, reader, observer, paths):
    data = {}
    for route in p.ROUTES:
        info = paired["runs"][route]
        code = p.identity(kind, route)
        check(
            p.digest(code) == info["source_sha256"] and code["software"] == paired["source"],
            "changed shared reader",
        )
        rows, elapsed = p.open_packet(paths[route], code, info["receipt"])
        validate = audit.query_packet if kind == "generation" else audit.text_packet
        data[route], cost = validate(
            rows, root, observer if route == "protected" else reader, route
        )
        check(
            elapsed == info["wall_seconds"] and p.digest(cost) == p.digest(paired["work"][route]),
            "changed resources",
        )
    analyze = summary.generation if kind == "generation" else summary.natural
    check(
        p.digest(analyze(data["native"], data["protected"])) == p.digest(paired["results"]),
        "parent numbers changed",
    )
    return data["native"], data["protected"]


def replay(a, root, source, paired, prior):
    state, model, gate = trial.frozen(
        a.gate_a, a.gate_b, source["gate"], fit, packets.identity(fit), root
    )
    check(
        state["totals"] == prior["fit"]
        and state["calibration"] == prior["calibration"]
        and state["manifest"] == packets.audit(root, fit, frozen=False),
        "changed training evidence",
    )
    reader = mix.Frozen(a.selector)
    observer = decisions.Observer(reader, model, gate)
    paths = {k: getattr(a, k) for k in p.ROUTES}
    lexical, protected = read_data(root, a.kind, paired, reader, observer, paths)
    print("verified both shared development packets", flush=True)
    if a.kind == "generation":
        switches = observer.generated()
        result = generation.apply(protected, switches)
        verify = independent.recompute(root, reader, state, protected)
        generation.verify(result, switches, verify)
        print("verified every switch and primary interval", flush=True)
        return result
    totals = {}
    for i, n in enumerate(p.SIZES):
        flags = [d for t in observer.traces[i::2] for d in t[-1]]
        check(len(flags) == 2048, "wrong text inventory")
        totals[str(n)] = decisions.coverage(flags)
    return dict(
        coverage=totals,
        effects={k: review.natural(root, lexical, protected, observer.text(k)) for k in core.RULES},
    )


def main():
    os.umask(0o077)
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("kind", choices=p.KINDS)
    cli.add_argument("--paired-sha256", required=True)
    cli.add_argument("--identity", action="store_true")
    cli.add_argument("--expected")
    paths = ("data", "selector", "gate-a", "gate-b", "out", *p.ROUTES)
    for key in paths:
        cli.add_argument("--" + key, type=Path)
    a = cli.parse_args()
    source, paired, prior = identity(a.kind, a.paired_sha256)
    if a.identity:
        print(p.digest(source))
        return
    check(
        a.expected == p.digest(source)
        and all(
            q and q.is_absolute() and q == q.resolve()
            for q in (getattr(a, k.replace("-", "_")) for k in paths)
        ),
        "wrong sources or paths",
    )
    root = fit.source._root(a.data)
    check(
        not a.out.exists()
        and not a.out.is_symlink()
        and a.out.parent.is_dir()
        and a.out.parent.stat().st_uid == os.geteuid()
        and not a.out.parent.stat().st_mode & 0o077
        and not any(
            a.out.is_relative_to(path) for path in (root, packets.ROOT, a.native, a.protected)
        )
        and sha(a.selector) == source["selector"],
        "untrusted output or selector",
    )
    with torch.inference_mode():
        result = replay(a, root, source, paired, prior)
    check(
        source == identity(a.kind, a.paired_sha256)[0]
        and sha(a.selector) == source["selector"]
        and sha(a.gate_a) == sha(a.gate_b) == source["gate"],
        "source changed",
    )
    print("receipt", fit.exclusive(a.out, dict(source=source, results=result)), flush=True)


if __name__ == "__main__":
    main()
