"""Read every revision and all ordinary-text pairs that change under chronological ordering."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from cycle_four import layout
from data import check, read, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation.long_context import digest
from remote_cues.__main__ import verified

from . import VERSION, lookup
from . import probe, routes

EXPECTED = "7dd4373474ce3b02db1b99e88102add2fd51e812f45f2530863c5efa80fb28b5"
SETUP = "3151b8b8ea4824a28d09e5dc16775ca37c1710dcfebcbbb37af92566701e6595"
TRAINING = "40e302991982dace9bf7847c59cfb1bc96bec3c226d8afb291668c7efb203754"
FILES = (
    ["bind.json"]
    + [f"revision-{i:02d}.json" for i in range(40)]
    + [f"language-{i:03d}.json" for i in range(236)]
)


def records(folder, pin, writing):
    check(folder.is_dir() and not folder.is_symlink(), "invalid private directory")
    files = {p.name for p in folder.glob("*.json")}
    check(
        1 <= len(files) <= len(FILES) and files == set(FILES[: len(files)]),
        "gaps in responses",
    )
    check(writing or len(files) == len(FILES), "incomplete responses")
    chain = hashlib.sha256()
    previous = [custody.consume(chain, folder / name) for name in FILES[: len(files)]]
    check(
        (writing and len(files) == 1 and pin is None) or chain.hexdigest() == pin,
        "missing or invalid receipt",
    )
    return previous, chain


def finalize(language, reference, baselines, subsets):
    check(
        len(language) == 236 and len(subsets) == len(reference) == len(baselines) == 40,
        "missing responses",
    )
    check(sum(row["changed"] for row in language) == 123, "unexpected text coverage")
    revisions = probe.summarize(subsets)
    actual = np.array([r["updated"]["native"]["exact"] for r in subsets])
    training = np.array([r["latest"] for r in reference])
    stale = np.array([r["updated"]["native"]["stale"] for r in subsets])
    gpu_stale = np.array([r["stale"] for r in reference])
    first = np.asarray(baselines, dtype=bool)
    check(
        (training + gpu_stale == 1).all() and (stale + actual <= 1).all(),
        "unmatched native outcomes",
    )
    check(int(first.sum()) == 28 and int(training.sum()) == 22, "wrong original scores")
    revisions.update(
        training_exact=int(training.sum()),
        training_stale=int(sum(r["stale"] for r in reference)),
        exact_disagreements=int((training != actual).sum()),
        stale_disagreements=int((gpu_stale != stale).sum()),
        outcome_disagreements=int(((training != actual) | (gpu_stale != stale)).sum()),
        native_newer_first=int(first.sum()),
        training_correct_when_newer_first=int(training[first].sum()),
        training_correct_when_older_first=int(training[~first].sum()),
        cpu_correct_when_newer_first=int(actual[first].sum()),
        cpu_correct_when_older_first=int(actual[~first].sum()),
    )
    rng = np.random.default_rng(42)
    weights = rng.multinomial(59, np.full(59, 1 / 59), size=(10000, 4)).reshape(
        10000, 236
    )
    ordinary = {}
    for mode in ("later", "earlier"):
        arr = np.array([r[mode] for r in language])
        check(
            arr.shape == (236, 2) and np.isfinite(arr).all(), "bad ordinary comparison"
        )
        average = arr.mean(0)
        bounds = np.quantile((weights @ arr) / 236, [0.025, 0.975], axis=0)
        ordinary[mode] = {
            name: dict(
                gain=float(average[k]),
                interval=bounds[:, k].tolist(),
                domains=dict(
                    zip(
                        layout.dev.DOMAINS,
                        arr[:, k].reshape(4, 59).mean(1).tolist(),
                        strict=True,
                    )
                ),
            )
            for k, name in enumerate(("live", "without_pointer"))
        }
    return dict(
        revisions=revisions,
        ordinary=ordinary,
        eligible_blocks=123,
        blocks=1888,
        targets=60416,
        documents_with_any_movement=sum(r["changed"] > 0 for r in language),
        changed_non_revision_controls=0,
    )


@torch.inference_mode()
def evaluate(root, pilot, private, receipt=None, replay=False):
    here = Path(__file__).parent
    file = here / "evidence/routes.json"
    check(
        sha(file) == SETUP and sha(here / "evidence/training.json") == TRAINING,
        "route or training registration mismatch",
    )
    decision = read(file)
    check(routes.evaluate(pilot) == decision, "different addresses or development cuts")
    check(
        decision["bindings"]["updated"]["later_changes"] > 0
        and all(
            not row["eligible"]
            for name, row in decision["bindings"].items()
            if name != "updated"
        ),
        "measure all changing non-update conditions separately before proceeding",
    )
    checkpoint, info, docs, _ = verified(root, pilot, 2048, "F2", EXPECTED)
    reference = read(checkpoint.with_name("dev-2048.json"))
    check(layout.cases(reference) == routes.PANEL, "wrong reference probes")
    metadata = dict(
        version=VERSION,
        source=info,
        setup=SETUP,
        training=TRAINING,
        code=digest(
            [sha(here / "DESIGN.md"), *[sha(p) for p in sorted(here.glob("*.py"))]]
        ),
    )
    if not replay:
        private.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not (private / FILES[0]).exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "wrong private files",
            )
            custody.emit(private / FILES[0], metadata)
    previous, chain = records(private, receipt, not replay)
    check(previous[0] == metadata, "wrong private binding")
    if not replay:
        model, identity = load(checkpoint, EXPECTED, 16384)
        check(identity == info["identity"], "wrong checkpoint")

    def retain(i, record):
        item = dict(ordinal=i, data=record)
        if i >= len(previous):
            check(not replay, "missing receipt")
            path = private / FILES[i]
            custody.emit(path, item)
            check(custody.consume(chain, path) == item, "write error")
            print(
                i, "completed receipt=" + chain.hexdigest(), file=sys.stderr, flush=True
            )
        else:
            check(previous[i] == item, "misordered response")
        return record

    language = []
    revisions = []
    baselines = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, (trial, source) in enumerate(
            zip(
                routes.trials(layout._documents(pilot)),
                reference["trials"],
                strict=True,
            ),
            1,
        ):
            domain, index, x, y, pos = trial
            check(
                (source["domain"], source["id"], source["source"])
                == (domain, index, layout.dev._digest(x)),
                "different revision source",
            )
            prefix = torch.from_numpy(x.astype("int64"))
            paths = lookup(prefix.int().view(4, -1, 16), torch.tensor([1022]))
            check(
                paths[1].flatten().tolist() == [False, False, True, False]
                and set(paths[0][2, 0].tolist()) == {pos // 16, 1014},
                "different probe address",
            )
            baselines.append(bool(paths[0][2, 0, 0] == 1014))
            if i < len(previous):
                result = previous[i]["data"]
            else:
                check(not replay, "missing binding")
                result = probe.probe(
                    model,
                    prefix,
                    y,
                    9000
                    + 20 * layout.dev.DOMAINS.index(domain)
                    + layout._ordinal(layout.dev.DOMAINS.index(domain), index),
                )
            check(
                set(result) == {"updated"}
                and set(result["updated"]) == {"native", "earlier", "later"},
                "incomplete intervention",
            )
            r = result["updated"]
            check(
                r["native"] == r["later" if baselines[-1] else "earlier"]
                and all(
                    set(v) == {"exact", "stale"}
                    and all(type(n) is int and n in (0, 1) for n in v.values())
                    and sum(v.values()) <= 1
                    for v in r.values()
                ),
                "invalid revision response",
            )
            revisions.append(retain(i, result))
        for i, doc in enumerate(docs, 41):
            if i < len(previous):
                result = previous[i]["data"]
            else:
                check(not replay, "missing text")
                result = probe.language(model, layout.dev._tensor(model, doc[None]))
            check(
                set(result) == {"later", "earlier", "changed"}
                and type(result["changed"]) is int
                and 0 <= result["changed"] <= 8
                and (
                    result["changed"]
                    or result["later"] == result["earlier"] == [0.0, 0.0]
                ),
                "wrong text comparison",
            )
            # Every serialized count must correspond to this document.
            addresses = lookup(
                torch.from_numpy(doc.astype("int32")).reshape(1, -1, 16),
                torch.arange(1008, 1024, 2),
            )
            check(result["changed"] == int(addresses[1].sum()), "changed block count")
            for label, k in (("later", 2), ("earlier", 3)):
                check(
                    not torch.equal(addresses[0], addresses[k])
                    or result[label] == [0.0, 0.0],
                    "different loss with unchanged addresses",
                )
            language.append(retain(i, result))
    return dict(
        registration=metadata,
        split="development",
        receipt=chain.hexdigest(),
        **finalize(language, reference["trials"], baselines, revisions),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pilot", "private"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--receipt")
    cli.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(cli.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
