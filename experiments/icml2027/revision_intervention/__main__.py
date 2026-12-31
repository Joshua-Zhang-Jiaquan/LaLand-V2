import argparse
import json
from pathlib import Path
import sys

import torch

from confirmation_training.binding import bind
from context_value.__main__ import take
from cycle_four import layout, campaign
from cycle_four_audit.gates import _file, TOKENS
from data import check, read, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation import linked
from evaluation.long_context import digest
from one_index import development
from remote_cues.__main__ import REGISTRATION
from revision_order import candidates
from . import score_doc, summary, validate

PIN = "31cddb38d392378190ea4a8976702940a740d2fec3fd9887cca0e1285d585378"
FILES = development.FILES[:9]
snapshot = bind(development.snapshot, FILES=FILES)


def prepare(root, pilot, arm, expected):
    here = Path(__file__).parent
    source = here.parent / "revision_transfer/evidence/through-4096.json"
    check(sha(source) == PIN, "changed comparison")
    evidence = read(source)["milestones"][-1]
    check(evidence["step"] == 4096, "wrong comparator step")
    ticket = read(_file(root / "locks" / "iterative-v4", REGISTRATION + ".json"))
    check(
        digest(ticket) == REGISTRATION
        and ticket["cases"] == layout.commitment(pilot, True),
        "changed trial set",
    )
    out = root / "results" / campaign.Recipe(**campaign.design(arm, 120)).id
    info, _ = take(root, 4096, arm, ticket, ticket["suffixes"])
    check(
        info == evidence["readers"][arm]
        and not info["blocked"]
        and info["checkpoint"] == expected,
        "changed run",
    )
    identity = dict(
        arm=arm,
        cycle=4,
        step=4096,
        seed=42,
        positions=TOKENS[4096],
        source=ticket["source"],
        release=ticket["release"],
        checkpoint=expected,
    )
    custody.validate(identity, expected, 16384)
    roster = [
        (meta, x, ann)
        for meta, x, ann in linked.documents(pilot, 0, 1)
        if meta["task"] == "update"
    ]
    report = read(_file(out, "dev-4096.json"))
    with _file(out, "training.jsonl").open() as stream:
        for _ in range(4096):
            entry = stream.readline()
    check(
        digest([json.loads(entry), read(_file(out, "step-004096.json")), report])
        == info["evidence"],
        "GPU replay mismatch",
    )
    gpu = [d for d in report["linked"]["records"] if d["task"] == "update"]
    check(
        len(gpu) == len(roster) == 8
        and all(
            all(ref[k] == v for k, v in meta.items())
            for ref, (meta, _, _) in zip(gpu, roster, strict=True)
        ),
        "wrong paired documents",
    )
    binding = dict(
        version="linked-order-v1",
        source=PIN,
        registration=REGISTRATION,
        identity=identity,
        precision="cpu-bf16",
        code=digest(
            [
                custody.implementation(4),
                sha(__file__),
                sha(here / "__init__.py"),
                sha(here / "DESIGN.md"),
                sha(candidates.__code__.co_filename),
                sha(linked.__file__),
                sha(development.__file__),
                sha(take.__code__.co_filename),
            ]
        ),
    )
    return binding, roster, gpu, out / "step-004096.pt"


@torch.inference_mode()
def run(root, pilot, arm, expected, private, receipt=None, replay=False):
    binding, roster, gpu, path = prepare(root, pilot, arm, expected)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "unexpected cache",
            )
            custody.emit(private / "bind.json", binding)
    cache, chain = snapshot(private, receipt, not replay)
    check(cache[0] == binding, "changed intervention binding")
    if not replay:
        m, identity = load(path, expected, 16384)
        check(identity == binding["identity"], "wrong checkpoint")
    output = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, ((meta, x, ann), reference) in enumerate(
            zip(roster, gpu, strict=True), 1
        ):
            if i < len(cache):
                doc = cache[i]
            else:
                check(not replay, "incomplete saved response")
                doc = score_doc(m, meta, x, ann)
            validate(doc, meta, reference)
            if i >= len(cache):
                dest = private / FILES[i]
                custody.emit(dest, doc)
                check(custody.consume(chain, dest) == doc, "different saved results")
                print(
                    i,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            output.append(doc)
    return dict(
        binding=binding,
        split="development",
        receipt=chain.hexdigest(),
        draws=10000,
        results=summary(output, gpu),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Order intervention at 4,096")
    for name in ("root", "pilot", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=campaign.ROSTER, required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
