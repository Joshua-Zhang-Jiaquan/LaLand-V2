"""Sequential timing, qualification and training within a single 8xH100 allocation."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

# microbatch, loss rows, number of parallel scan chunks, tile size.
CHOICES = {name: (16, 4096, 16, 32) for name in ("J", "K", "I", "G", "H")}
CHOICES["A"] = (8, 512, 1, 32)
RETENTION = {"I": (40,7), "J": (44,7), "K": (46,8), "G": (32,7), "H": (38,8), "A": (0,0)}
CE_LIVE = {"I": 54, "J": 57, "K": 59, "G": 0, "H": 0, "A": 0}
GIB = 2**30
N = 12
WARM = 2


def read(p):
    return json.loads(p.read_text())


def publish(p, value):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def require(ok, desc):
    if not ok:
        raise ValueError(desc)


def summarize(path, name, variant, start):
    run = read(path / "run.json")
    micro, chunk, group, tile = CHOICES[name]
    layout = dict(micro=micro, accumulation=16//micro, local=8, world=8, sharded=False)
    require(run["layout"] == layout and run["config"].get("ce_chunk",64) == chunk
            and run["variant"] == variant and run["phase"] == "screen"
            and run["branch"] == start and run["seed"] == 42, "unexpected run")
    require(run["config"].get("defer_sync", False) == (group > 1)
            and run["config"].get("scan_group", 1) == group
            and run["config"].get("scan_tile", 32) == tile, "wrong scan or sync mode")
    budget, power = RETENTION[name]
    require(run["config"].get("ce_live_gib",0) == CE_LIVE[name], "CE cache setting")
    require(run["config"].get("activation_gib",0) == budget and
            run["config"].get("min_power",0) == power, "wrong retention profile")
    rows = [json.loads(line) for line in (path/"train.jsonl").read_text().splitlines()]
    require(len(rows) == N and len({r["attempt"] for r in rows}) == 1, "incomplete trial")
    for step, r in enumerate(rows, start+1):
        require(r["step"] == step and r["positions"] == 524288 and r["padding"] == 0,
                "wrong token budget")
        require(0 < r["peak_allocated"] <= r["peak_reserved"] <= r["peak_board_estimate"] <= 73*GIB, "memory")
        require(all(0 < r[k] < math.inf for k in ("seconds","ce","active_targets")), "metrics")
        owners = ("L",) if not start else ("L","H","interface")
        require(all(0 < r["grad"][k] < math.inf for k in owners), "gradients")
        require(not start or 0 < r["gate"] < math.inf, "inactive H gate")
    dev = rows[-1]["validation"]
    require(set(dev) == {"english","chinese","math","qa"} and
            all(0 < x < math.inf for x in dev.values()), "dev")
    measured = rows[WARM:]
    cached = sum(x["cached_ce_rows"] for x in measured)
    targets = sum(x["active_targets"] for x in measured)
    require(0 <= cached <= targets and bool(cached) == bool(CE_LIVE[name]), "CE cache coverage")
    info = dict(ce_live_gib=CE_LIVE[name], cached_fraction=cached/targets, name=name, micro=micro, accumulation=16//micro, ce_chunk=chunk,
                scan_group=group, scan_tile=tile, defer_sync=group > 1,
                peak_allocated_GiB=max(r["peak_allocated"] for r in rows)/GIB,
                peak_board_GiB=max(r["peak_board_estimate"] for r in rows)/GIB,
                activation_gib=budget, min_power=power,
                warmup=WARM, measured=len(measured), validation=dev,
                tokens_per_second=sum(r["positions"] for r in measured)/sum(r["seconds"] for r in measured),
                peak_GiB=max(r["peak_reserved"] for r in rows)/GIB,
                ce=[r["ce"] for r in rows])
    same = ([run[k] for k in ("data","target","foundation","source","seed","horizon")],
            [[r[k] for k in ("step","sources","active_targets","lr_L","lr_H")] for r in rows])
    return info, same


def rank(trials, excluded):
    control = next(n for n in ("G", "H", "A") if n in trials)
    ref, signature = trials[control]
    valid = []
    for name, (info, sig) in trials.items():
        require(sig == signature, "different data, target or learning-rate schedule")
        train_delta = max(abs(x-y) for x,y in zip(info["ce"],ref["ce"],strict=True))
        dev_delta = max(abs(v-ref["validation"][k]) for k,v in info["validation"].items())
        info.update(control=control, max_ce_delta=train_delta, max_dev_delta=dev_delta,
                    speedup=info["tokens_per_second"]/ref["tokens_per_second"])
        if max(train_delta,dev_delta) > 0.03:
            excluded[name] = dict(reason="CE drift above 0.03", trial=info)
        else:
            valid.append(info)
    best = max(x["tokens_per_second"] for x in valid)
    # At comparable speed prefer the option using more of the requested budget.
    return sorted(valid, key=lambda x: (
        x["tokens_per_second"] >= 0.97 * best,
        x["peak_board_GiB"] if x["tokens_per_second"] >= 0.97 * best else 0,
        x["tokens_per_second"]), reverse=True)


def stage(root, store, variant, start, stop):
    prefix = root / variant
    folder = root / ("sweep-" + variant)
    folder.mkdir()
    base = ["--size","pilot","--variant",variant,"--seed","42","--context","4096","--stride","8",
            "--rounds","2","--data",str(store),"--save-every","250","--horizon","3815"]
    if start:
        base += ["--history","--foundation",str(root/"low"/"step-00000954")]
    else:
        base += ["--no-history"]

    def launch(name, action, out, *extras):
        if (root.parent/"hold").exists():
            raise RuntimeError("hold requested")
        micro, chunk, group, tile = CHOICES[name]
        label = f"{variant} {name} {action}"
        log = folder / f"{name}-{action}.log"
        print(label, flush=True)
        (root/"status").write_text(label+"\n")
        args = ["bash","scripts/hl.sh",action,*base,"--micro",str(micro),"--ce-chunk",str(chunk),
                "--steps",str(start+N if action=="screen" else stop),"--out",str(out),*map(str,extras)]
        if group > 1:
            args.extend(["--defer-sync", "--scan-group", str(group), "--scan-tile", str(tile)])
        budget, power = RETENTION[name]
        args.extend(["--activation-gib", str(budget), "--min-power", str(power)])
        args.extend(["--ce-live-gib", str(CE_LIVE[name])])
        with log.open("x") as f:
            rc = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc:
            print(label, "failed", log, flush=True)
            raise subprocess.CalledProcessError(rc,args)

    trials, excluded = {}, {}
    for name in CHOICES:
        if name == "A" and ("G" in trials or "H" in trials):
            continue
        out = folder / (name + "-screen")
        try:
            launch(name,"screen",out)
            trials[name] = summarize(out,name,variant,start)
            publish(folder/(name+".json"),trials[name][0])
        except (subprocess.CalledProcessError, ValueError) as error:
            if name == "A":
                raise
            excluded[name] = dict(reason=str(error))
            publish(folder/"excluded.json",excluded)
    ranked = rank(trials,excluded)
    publish(folder/"ranking.json",dict(ranked=ranked,excluded=excluded))
    failures = {}
    for trial in ranked:
        name = trial["name"]
        probe, profile = [folder / f"{name}-{kind}" for kind in ("probe","profile")]
        proofs = ("--probe",probe,"--profile",profile)
        try:
            launch(name,"probe",probe)
            launch(name,"profile",profile,"--probe",probe)
            launch(name,"check",prefix,*proofs)
        except subprocess.CalledProcessError as error:
            failures[name] = str(error)
            publish(folder/"qualification-failures.json",failures)
            continue
        receipt = read(profile/"receipt.json")
        publish(folder/"winner.json",dict(**trial, profile=receipt))
        launch(name,"train",prefix,*proofs)
        require((prefix/f"step-{stop:08d}"/"complete.json").is_file(),"missing final checkpoint")
        return
    raise RuntimeError("No eligible configuration passed the release checks")


if __name__ == "__main__":
    root, store = map(Path, sys.argv[1:])
    stage(root,store,"low",0,954)
    stage(root,store,"iterative",954,3815)
