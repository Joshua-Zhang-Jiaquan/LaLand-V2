"""Export and validate case-free S17 decision evidence from the two fixed releases."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import stat
import os

from route_switch import reconcile

HERE = Path(__file__).resolve().parent
SCREENS = HERE.parents[2] / "results/icml2027/screens"
G, T = "generation", "text"
SOURCE = {
    G: "7fdd3a4807e3d09e19136eb823e65846e52f72bb953cac40367d50e9cee9f9fe",
    T: "70abc403579f5323fc32f54d41dd6e1a4e06ad2510b82c31ee11e3bb9476945e",
}
RAW = {
    G: "f1172c2b0ac746eb3e0d4e246f05d945c7ce29ca8d037739af6a54406b9a97c4",
    T: "3991acabecb14c6638038a17a4a441c161f9b08ea6c19d9b097c68000bb217b6",
}
PUBLISH = {G: RAW[G], T: "8c7af900d50d264003734efeff2410e919c7e561848bad4fdfbaec0d6d8b914b"}
FIELDS = {"source", "receipt", "execution", "results", "development_component_passed"}
# These counters are mechanical consequences of the deployed plan. Omit traffic
# depending on which IDs or postings were present on the one mixed suffix.
WORK = dict(
    accepted=1,
    declined=7,
    bank_preparations=1,
    prepared_blocks=8,
    causal_slots=256,
    mixed_causal_slots=4,
    copy_id_pages=16,
    gate_decisions=8,
    gate_id_pages=16,
    gate_visible_pages=8,
    index_queries=8,
    key_pages=24,
    value_pages=24,
    pointer_extra_lookups=8,
    protected_queries=8,
    native_queries=0,
    lexical_pairs_reused=8,
)
REPLAY = dict(
    mixed_documents=1,
    parent_batches=1,
    parent_route_documents=4,
    parent_totals_checked=12,
    parent_blocks=32,
    protected_decisions=16,
    one_row_blocks=8,
)
ERRORS = (
    "max_parent_nll_error",
    "max_block_nll_error",
    "max_document_nll_error",
    "max_address_mass_error",
)


def need(test, why):
    if not test:
        raise ValueError(why)


def sha(value):
    return sha256(value).hexdigest()


def stable(value):
    return sha(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def read(path, pin):
    need(path.resolve() == path and path.is_file(), "missing aggregate")
    raw = path.read_bytes()
    need(sha(raw) == pin, "different aggregate")
    value = json.loads(raw)
    need(raw == encode(value), "noncanonical aggregate")
    return value


def export(kind, a, b):
    need(kind in SOURCE and not a.samefile(b), "two different input files required")
    v = read(a, RAW[kind])
    need(
        read(b, RAW[kind]) == v
        and set(v) == FIELDS
        and stable(v["source"]) == SOURCE[kind]
        and v["receipt"] is None,
        "wrong repeated result",
    )
    if kind == T:
        raw = v["execution"]
        keep = (*REPLAY, *ERRORS, "changed_block_sums")
        need(set(raw) == {*keep, "work"}, "unexpected mixed document fields")
        v["execution"] = {
            **{key: raw[key] for key in keep},
            "work": {key: raw["work"][key] for key in WORK},
        }
    else:
        need(v["execution"] is None, "generation results already have direct scores")
    return v


def mixed(row):
    need(
        set(row) == {*REPLAY, *ERRORS, "changed_block_sums", "work"}
        and all(type(row[k]) is int and row[k] == v for k, v in REPLAY.items())
        and row["work"] == WORK
        and all(type(x) is int for x in row["work"].values()),
        "unmatched parent counts or logical work",
    )
    need(
        all(type(row[k]) is float and math.isfinite(row[k]) and row[k] >= 0 for k in ERRORS)
        and row["max_parent_nll_error"] <= 1e-7,
        "unexpected error or missing match",
    )
    n = row["changed_block_sums"]
    need(
        type(n) is int
        and 0 <= n <= 8
        and (n > 0) == (row["max_block_nll_error"] > 0)
        and row["max_document_nll_error"] <= n * row["max_block_nll_error"] + 1e-10,
        "inconsistent one-row deviations",
    )


def verify(kind, report):
    s = report["source"]
    need(
        kind in SOURCE
        and set(report) == FIELDS
        and stable(s) == SOURCE[kind]
        and s["kind"] == kind
        and s["split"] == "development"
        and s["eligible_for_nomination"] is False
        and report["receipt"] is None
        and s["scheduled_training"] is False
        and s["exploratory"] is True
        and s["seed"] == 20261229
        and s["draws"] == 10000,
        "wrong intervention or scope",
    )
    parent = read(SCREENS / f"shared-{kind}.json", s["paired_sha256"])
    prior = read(HERE.parent / f"signature_dev/{kind}.json", s["lookup_sha256"])
    need(
        s["previous"] == stable(prior["source"]) and parent["family"] == kind,
        "incorrect comparator identity",
    )
    if kind == T:
        mixed(report["execution"])
        test = reconcile.text
    else:
        need(report["execution"] is None, "unexpected generation evidence")
        test = reconcile.generation
    status = test(report["results"], parent["results"], prior["results"])
    need(status is report["development_component_passed"], "different rule")
    return status


def load(kind):
    return read(SCREENS / f"joint-{kind}.json", PUBLISH[kind])


def review():
    return all([verify(kind, load(kind)) for kind in (G, T)])


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--export", choices=(G, T))
    cli.add_argument("--pair", nargs=2, type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.export:
        q = args.output
        need(
            args.pair
            and q
            and q.is_absolute()
            and q == q.resolve()
            and not q.is_relative_to(HERE.parents[2])
            and q.parent.stat().st_uid == os.getuid()
            and stat.S_IMODE(q.parent.stat().st_mode) == 0o700,
            "new restricted output required",
        )
        result = export(args.export, *args.pair)
        verify(args.export, result)
        raw = encode(result)
        with q.open("xb") as f:
            f.write(raw)
        need(read(q, sha(raw)) == result, "different readback")
        print("reviewed", args.export, sha(raw))
    else:
        need(not args.pair and not args.output, "unexpected options")
        print("joint development rule met", review())


if __name__ == "__main__":
    main()
