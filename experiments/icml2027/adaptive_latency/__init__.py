"""Four generated request paths on identical accepted tokens."""
from pathlib import Path
from statistics import median
import re

from first_latency import fixture, provenance
from restart_audit import check, digest, file_hash

HERE=Path(__file__).resolve().parent
PLAN="f938e965968262261279ecf39247db4bd177d5fffd5f21191e6ff7d92065a889"
ORDERS=(("N16","A16","N4","A4"),("A16","A4","N16","N4"),
        ("A4","N4","A16","N16"),("N4","N16","A4","A16"))
CASES=("repeat","short","absent")
PATHS=("N4","N16","A4","A16")
SIZE=3840
ACCEPT=8
COLS=("prefill","first","later","ttft","total")
CLOCKS=("cpu","wall")
PAIRS=(("N16","A16"),("N4","A4"),("A4","A16"),("N4","A16"))
KEYS=("native","posterior","keyed","adaptive")


def public(case):
    check(case in CASES,"unknown case")
    x,y=fixture("absent" if case=="short" else case)
    if case=="short":
        x[45:48]=x[-3:]
    check(len(x)==16128 and len(y)==ACCEPT,"wrong generated length")
    return tuple(x),tuple(y)


def verify_prompts():
    tails=set()
    for case,match in zip(CASES,(16,3,0),strict=True):
        x,y=public(case)
        tails.add((x[-SIZE:],y))
        # Measure matching IDs preceding each observed successor, excluding the
        # actual query. Low IDs appear only in the fixture marker positions.
        def best(ids):
            ends=[i for i in range(1,len(ids)) if ids[i-1]==ids[-1]]
            return max((j for i in ends for j in range(1,min(i,16)+1)
                        if ids[i-j:i]==ids[-j:]), default=0)
        check(best(x)==match and best(x[-SIZE:])==0,"wrong fixture branch")
    check(len(tails)==1,"short neural inputs differ")


def blocks():
    for i,order in enumerate(ORDERS):
        for case in CASES:
            yield i,case,order


def identity():
    check(file_hash(HERE/"DESIGN.md")==PLAN,"changed plan")
    verify_prompts()
    prior=provenance()
    packages=("adaptive_latency","adaptive_greedy","backoff_state","copy_path",
              "suffix_cache","dual_greedy","short_index","suffix_packed","suffix_native")
    files={f"{pkg}/{p.name}":file_hash(p) for pkg in packages
           for p in sorted((HERE.parent/pkg).iterdir()) if p.suffix in (".py",".cpp",".h",".hpp")}
    return dict(schema="f2-adaptive-cost-v1",design=PLAN,source=digest(files),
                earlier=digest(prior),checkpoint=prior["checkpoint"],seed=42,step=11778,
                clock_unit="ns",positions=10**10,accepted=ACCEPT,precision=prior["precision"],
                batch=1,threads=1,generated={k:digest(public(k)) for k in CASES},
                bootstrap=10000,requests=48,training=False)


def valid(h):
    return type(h) is str and bool(re.fullmatch("[a-f0-9]{64}",h))


def phases(t):
    check(type(t) is list and len(t)==3 and all(type(n) is int and n>0 for n in t),"clock")
    return dict(zip(COLS,(*t,t[0]+t[1],sum(t)),strict=True))


def quantiles(rows):
    import numpy as np
    rng=np.random.Generator(np.random.PCG64(42))
    ratios=np.array(rows,dtype=np.float64)
    check(ratios.shape==(12,) and np.isfinite(ratios).all() and ratios.min()>0,"clock ratios")
    grid=ratios.reshape(4,3)
    samples=np.concatenate([grid[rng.integers(4,size=(10000,4)),j] for j in range(3)],axis=1)
    return np.quantile(np.median(samples,axis=1),(.025,.975)).tolist()


def summarize(rows):
    result={}
    for clock in CLOCKS:
        measures=[{r["path"]:phases(r[clock]) for r in b["runs"]} for b in rows]
        values={p:{name:[obs[p][name] for obs in measures] for name in COLS} for p in PATHS}
        def median_ns(scope):
            return {name:median(series) for name,series in scope.items()}
        def compare(left,right):
            output={}
            for column in COLS:
                pairs=[a/b for a,b in zip(values[left][column],values[right][column],strict=True)]
                output[column]=dict(median=median(pairs),low=min(pairs),high=max(pairs),
                                    faster=sum(x>1 for x in pairs))
                if (left,right,column,clock)==("N16","A16","total","cpu"):
                    output[column]["ci95"]=quantiles(pairs)
                    output[column]["met"]=output[column]["ci95"][0]>1.
            return output
        result[clock]=dict(timings={p:median_ns(values[p]) for p in PATHS},
                           ratios={l+"/"+r:compare(l,r) for l,r in PAIRS})
    return result


def verify(record):
    check(type(record) is dict and set(record)=={"identity","runtime","controls","blocks","report"}
          and digest(record["identity"])==digest(identity()),"wrong experiment")
    env=record["runtime"]
    check(type(env) is dict and set(env)=={"torch","numpy","compiler","exact_library","short_library"}
          and all(valid(env[k]) for k in ("compiler","exact_library","short_library"))
          and all(type(env[k]) is str and re.fullmatch("[0-9A-Za-z.+_-]{1,64}",env[k])
                  for k in ("torch","numpy")),"environment")
    ctrl=record["controls"]
    check(type(ctrl) is dict and set(ctrl)==set(CASES),"missing control cases")
    recent=set()
    for case in CASES:
        targets=ctrl[case]
        check(type(targets) is dict and set(targets)==set(PATHS),"missing path")
        for path in PATHS:
            item=targets[path]
            check(type(item) is dict and set(item)=={"native","full","unpacked","initial"}
                  and valid(item["full"]) and valid(item["native"]),"control signature")
            if path.startswith("N"):
                check(item==dict(native=item["full"],full=item["full"],unpacked=None,initial=None),
                      "unexpected native control")
            else:
                mode=case if path=="A16" else "absent"
                check(item["unpacked"]==item["full"] and item["initial"]==mode
                      and item["native"]==targets["N4"]["native"],"adapter parity")
        recent.add((targets["N4"]["full"],targets["A4"]["full"]))
    check(len(recent)==1,"short controls changed")
    rows=record["blocks"]
    check(type(rows) is list and len(rows)==12,"incomplete timing")
    for item,(i,name,order) in zip(rows,blocks(),strict=True):
        check(type(item) is dict and set(item)=={"case","pass","runs"} and item["case"]==name
              and type(item["pass"]) is int and item["pass"]==i and type(item["runs"]) is list
              and len(item["runs"])==4,"wrong block or number of requests")
        for row,path in zip(item["runs"],order,strict=True):
            check(type(row) is dict and set(row)=={"path","signature",*CLOCKS}
                  and row["path"]==path and row["signature"]==ctrl[name][path]["full"],
                  "unexpected path order or changed prediction")
    check(digest(record["report"])==digest(summarize(rows)),"changed duration or stats")
    return record
