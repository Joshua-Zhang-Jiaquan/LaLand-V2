"""Rebuild six S17/S21-24/S31 post-update training prices before any continuation."""

import argparse
import json
from pathlib import Path

from data import check, read, sha
from evaluation.long_context import digest
from finalist_dev import reports
from training import config, audit

ARMS = ("s17-lexical-s42", "s21-local-s42", "s22-persistent-s42", "s23-latent-s42",
        "s24-latent-persistent-s42", "s31-one-s42")


def build(private, data, public):
    releases = config.releases(data)
    prep = audit.receipt(private / "results/obj-a1r1-s42",128)
    results = {}
    for key in ARMS:
        path = public / (key + ".json")
        folder = private / "results" / key
        check(sha(private / "screen/reports" / path.name) == sha(path), "published input changed")
        x = read(path)
        teacher = prep if x["recipe"]["teacher_sha256"] else None
        packet = audit.receipt(folder,512)
        row = reports.snapshot(x,packet,releases,expected_report=digest(x),teacher=teacher)
        events = [json.loads(v) for v in (folder/"cost.jsonl").read_bytes().splitlines()]
        prices = [r["hours"] for r in events if r["step"] == 512 and r["event"] == "checkpoint"]
        exits = [r["hours"] for r in events if r["step"] == 512 and r["event"] == "exit"]
        check(len(prices) == 1 and exits == [row["exit_hours"]] and
              row["hours"] <= prices[0] <= row["exit_hours"] and row["id"] == key
              and row["step"] == 512, "unverified price")
        results[key] = dict(checkpoint=row["checkpoint"], report_sha256=sha(path),
                            sidecar_sha256=sha(folder/"step-000512.json"),
                            post_update=row["hours"], saved=prices[0], trainer_exit=exits[0],
                            preparation=row["teacher_hours"], scheduler=row["scheduler_hours"],
                            comparison_price=row["hours"]+row["teacher_hours"],
                            through_exit=exits[0]+row["teacher_hours"])
    return dict(protocol="state-endpoint-prices-v1", split="development", seed=42,
                step=512, positions=268435456, world=8, unit="H100-hours",
                measured_same_positions=True, matched_cost=False, arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("private","data","public","out"):
        parser.add_argument("--" + name,type=Path,required=True)
    args = parser.parse_args()
    r = build(args.private,args.data,args.public)
    with args.out.open("x") as f:
        json.dump(r,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(sha(args.out))
