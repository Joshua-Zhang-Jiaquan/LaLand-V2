"""Export one training-only teacher preparation clock for the two latent screens."""

import argparse
import json
from pathlib import Path

from campaign import matrix
from data import check, read, sha
from finalist_dev import reports
from training import audit


def build(private):
    origin = private / "results" / "obj-a1r1-s42"
    meta = audit.receipt(origin,128)
    check(meta["recipe"]["id"] == origin.name and meta["sha256"] == matrix.TEACHER_DIGEST,
          "wrong teacher")
    rows = [json.loads(row) for row in (origin/"training.jsonl").read_bytes().splitlines()]
    check(rows[127]["step"] == 128 and rows[127]["hours"] == meta["hours"],
          "unverified training clock")
    refs = {}
    for key in ("s23-latent-s42","s24-latent-persistent-s42"):
        path = private/"screen"/"reports"/(key+".json")
        arm = read(path)
        check(arm["recipe"]["id"] == key and arm["step"] == 512
              and arm["split"] == "development" and arm["status"] == "complete"
              and reports._teacher(arm["recipe"],meta) == meta["hours"],
              "different student recipe")
        refs[key] = sha(path)
    return dict(protocol="latent-preparation-v1", split="training", teacher=origin.name,
                teacher_hours=meta["hours"], checkpoint=meta["sha256"], step=meta["step"],
                positions=meta["tokens"], seed=meta["seed"], world=meta["world"],
                source=meta["source"], inventory=meta["inventory"], student_reports=refs,
                teacher_sidecar=sha(origin/"step-000128.json"),
                training_sha256=sha(origin/"training.jsonl"),
                includes_student_forward=False, clock="trainer-after-update-before-save")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    r = build(args.private)
    with args.out.open("x") as f:
        json.dump(r,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(sha(args.out))
